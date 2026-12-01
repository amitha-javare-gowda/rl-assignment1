#!/usr/bin/env bash
# CartPole-v1 REINFORCE: Part 1 (none), Part 2 (value), comparison (mean); 5 seeds each,
# then 500-episode rollouts of the best and the final model of every run. ~10 min on 2 cores.
cd "$(dirname "$0")/.."
P=${PARALLEL:-2}
jobs=()
for b in none value mean; do for s in 0 1 2 3 4; do
  jobs+=("python3 train_cartpole_pg.py --baseline $b --seed $s --episodes 1500 --quiet --out results/cartpole/${b}_seed$s && python3 evaluate_pg.py --game cartpole --ckpt results/cartpole/${b}_seed$s/best.pt --out results/cartpole/${b}_seed$s/eval_best && python3 evaluate_pg.py --game cartpole --ckpt results/cartpole/${b}_seed$s/final.pt --out results/cartpole/${b}_seed$s/eval_final")
done; done
printf '%s\n' "${jobs[@]}" | xargs -P $P -I{} bash -c "{} > /dev/null 2>&1 && echo done: {}" | cut -c1-90
