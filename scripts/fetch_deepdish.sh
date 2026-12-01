#!/usr/bin/env bash
# Run on your Mac: copy the Pong results (logs, plots, evaluations, best/final models) back here.
cd "$(dirname "$0")/.."
NETID=${NETID:-xas1117}; HOST=${HOST:-mlds-deepdish1.ads.northwestern.edu}
mkdir -p results/pong
rsync -av --exclude 'last.pt' "$NETID@$HOST:~/rl-assignment1/results/pong/" results/pong/
