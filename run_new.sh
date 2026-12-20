#!/usr/bin/env bash
# The two NEW methods x 5 folds = 10 runs (about 6-7 hours). Finished runs are skipped.
# Start:  nohup bash run_new.sh > run_new.log 2>&1 &
SEEDS="${SEEDS:-42}"
for seed in $SEEDS; do
  for fold in 0 1 2 3 4; do
    for v in mt_gate mt_camloss; do
      python train.py --variant "$v" --fold "$fold" --seed "$seed" --batch 4 --mixed
    done
  done
done
python aggregate.py
