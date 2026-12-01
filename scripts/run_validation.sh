#!/usr/bin/env bash
# All validation experiments. Needs results/cartpole/* (scripts/run_cartpole.sh) first.
cd "$(dirname "$0")/.."
python3 -m validation.shuttle_checks
python3 -m validation.pg_exact_gradient
python3 -m validation.pg_cartpole_variance --run results/cartpole/value_seed0
python3 -m validation.pg_collapse
python3 -m validation.pg_trace_and_pong_checks
