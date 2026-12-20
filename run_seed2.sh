#!/usr/bin/env bash
# Second seed for the four key variants (about 10-11 h).  nohup bash run_seed2.sh > run_seed2.log 2>&1 &
for fold in 0 1 2 3 4; do
  for v in cls_aug mt_aug mt_gate mt_camloss; do
    python train.py --variant "$v" --fold "$fold" --seed 43 --batch 4 --mixed
  done
done
python aggregate.py
