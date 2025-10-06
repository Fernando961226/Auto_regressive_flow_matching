#!/bin/bash

python train.py \
# torchrun --standalone --nproc_per_node=3 train.py \
--dataset=cifar10 \
--model_type=ARDiT \
--data_path=./data/cifar10_data \
--batch_size=64 \
--class_drop_prob=1.0 \
--cfg_scale=0.0 \
--compute_fid \
--ode_method euler \
--ode_options '{"nfe": 50, "strategy": "flow"}' \
--use_ema \
--edm_schedule \
--eval_frequency=1 \
--compute_fid \
--fid_samples=500 \
--test_run
--use_wandb \
--wandb_project=flow_matching \
--output_dir=./output_dir/cifar10 \


