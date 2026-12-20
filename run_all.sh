#!/usr/bin/env bash
# Main experiment: 4 variants x 5 folds (seed 42). Finished runs are skipped, so it can be stopped and restarted.
# Long job (about 8 h on an RTX 3050 laptop GPU):  nohup bash run_all.sh > run_all.log 2>&1 &
SEEDS="${SEEDS:-42}"
for seed in $SEEDS; do
  for fold in 0 1 2 3 4; do
    for v in cls_noaug cls_aug mt_noaug mt_aug; do
      python train.py --variant "$v" --fold "$fold" --seed "$seed" --batch 4 --mixed
    done
  done
done
python aggregate.py
