#!/usr/bin/env bash
# Pong-v5 policy gradient on ONE GPU card, Part 1 (no baseline) or Part 2 (value baseline).
# Usage (inside tmux):  CUDA_VISIBLE_DEVICES=0 bash scripts/run_pong.sh none
#                       CUDA_VISIBLE_DEVICES=0 bash scripts/run_pong.sh value
# Learning-rate check (handout value):  LR=0.01 EPISODES=3000 CUDA_VISIBLE_DEVICES=0 bash scripts/run_pong.sh none
# Rerun the same command after any stop: it resumes from results/pong/<baseline>/last.pt.
set -e
cd "$(dirname "$0")/.."
source .venv/bin/activate 2>/dev/null || true
B=${1:-none}
OUT=results/pong/$B${LR:+_lr$LR}
W=${WORKERS:-10}
mkdir -p $OUT
RESUME=""; [ -f $OUT/last.pt ] && RESUME="--resume"
python train_pong_pg.py --baseline $B --episodes ${EPISODES:-12000} --workers $W --batch 10 ${LR:+--lr $LR} \
    --max-hours ${MAX_HOURS:-20} --out $OUT $RESUME 2>&1 | grep --line-buffered -v -E "A.L.E|Stella" | tee -a $OUT/train.log
python evaluate_pg.py --game pong --ckpt $OUT/best.pt --episodes 500 --workers $W 2>&1 | tee $OUT/eval.log
