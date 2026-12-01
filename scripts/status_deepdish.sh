#!/usr/bin/env bash
# Run on your Mac: latest progress line of each Pong run.
NETID=${NETID:-xas1117}; HOST=${HOST:-mlds-deepdish1.ads.northwestern.edu}
ssh "$NETID@$HOST" 'cd ~/rl-assignment1 && for d in none value none_lr0.01; do echo "== $d"; tail -n 1 results/pong/$d/train.log 2>/dev/null; [ -f results/pong/$d/eval.log ] && tail -n 1 results/pong/$d/eval.log; done; tmux ls 2>/dev/null'
