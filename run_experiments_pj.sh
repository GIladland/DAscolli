#!/bin/bash

export SAVEPATH=/data/engs-pnpl/lina4368/projects/brainai/saved
export DATAPATH=/data/engs-pnpl/datasets

subsample_ratios=(0.01 0.02 0.04 0.07 0.13 0.24 0.50 1.0)
seeds=(20 30 40)

for seed in "${seeds[@]}"; do
    for ratio in "${subsample_ratios[@]}"; do
        sbatch --qos=standard -p short --mem=64G --gres=gpu:1 \
            --cpus-per-task=8 --time=11:59:00  \
            --constraint='gpu_cc:8.0|gpu_cc:8.9|gpu_cc:9.0' \
            --wrap="python -m sentence_decoding.grids.test_pj --train-subsample-ratio ${ratio} --seed ${seed}"
    done
done

# Dropped constraint for throughput --constraint='gpu_cc:8.0|gpu_cc:8.9|gpu_cc:9.0' \

