#!/usr/bin/env bash
# Run on your Mac (Northwestern VPN on). Pushes this repo to GitHub, then on deepdish:
# clones/updates it, sets up the environment once, picks the least-used GPUs and starts the
# three Pong runs in detached tmux sessions (they keep running after you disconnect).
#   bash scripts/launch_deepdish.sh            # default host mlds-deepdish1
#   HOST=mlds-deepdish3.ads.northwestern.edu bash scripts/launch_deepdish.sh
set -e
cd "$(dirname "$0")/.."
NETID=${NETID:-xas1117}
HOST=${HOST:-mlds-deepdish1.ads.northwestern.edu}
GHUSER=$(gh api user --jq .login)
REPO=rl-assignment1

# 1. GitHub
[ -d .git ] || git init -q -b main
git add -A
git diff --cached --quiet || git commit -q -m "Shuttle MDP, policy gradient for CartPole and Pong"
gh repo view "$GHUSER/$REPO" >/dev/null 2>&1 || gh repo create "$REPO" --public --source=. --remote=origin
git remote get-url origin >/dev/null 2>&1 || git remote add origin "https://github.com/$GHUSER/$REPO.git"
git push -q -u origin main
echo "pushed to https://github.com/$GHUSER/$REPO"

# 2. deepdish
ssh "$NETID@$HOST" "GHUSER=$GHUSER REPO=$REPO bash -s" <<'REMOTE'
set -e
cd ~
if [ -d "$REPO/.git" ]; then git -C "$REPO" pull -q; else git clone -q "https://github.com/$GHUSER/$REPO.git"; fi
cd "$REPO"
[ -x .venv/bin/python ] || bash scripts/setup_env.sh
echo "host $(hostname), $(nproc) CPUs"
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader
# three least-used GPUs (reuse if fewer exist; the networks are small)
mapfile -t G < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -k2 -n | cut -d, -f1 | tr -d ' ')
g0=${G[0]}; g1=${G[1]:-$g0}; g2=${G[2]:-$g1}
W=$(( $(nproc) / 3 )); [ $W -gt 10 ] && W=10; [ $W -lt 2 ] && W=2
for s in pong_none pong_value pong_lr; do tmux has-session -t $s 2>/dev/null && { echo "$s already running, left alone"; continue; }
  case $s in
    pong_none)  tmux new -d -s $s "WORKERS=$W CUDA_VISIBLE_DEVICES=$g0 bash scripts/run_pong.sh none; bash" ;;
    pong_value) tmux new -d -s $s "WORKERS=$W CUDA_VISIBLE_DEVICES=$g1 bash scripts/run_pong.sh value; bash" ;;
    pong_lr)    tmux new -d -s $s "LR=0.01 EPISODES=3000 WORKERS=$W CUDA_VISIBLE_DEVICES=$g2 bash scripts/run_pong.sh none; bash" ;;
  esac
  echo "started $s"
done
echo "GPUs used: none=$g0 value=$g1 lr=$g2, $W workers each; first progress lines in ~2 minutes:"
sleep 150
for d in none value none_lr0.01; do echo "== $d"; tail -n 2 results/pong/$d/train.log 2>/dev/null || echo "(no output yet)"; done
REMOTE
