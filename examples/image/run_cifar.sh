#!/bin/bash
# torchrun --standalone --nproc_per_node=3 train.py \
python train.py \
--dataset=cifar10 \
--data_path=./data/cifar10_data \
--batch_size=64 \
--epochs=1 \
--class_drop_prob=1.0 \
--cfg_scale=0.0 \
--compute_fid \
--ode_method heun2 \
--ode_options '{"nfe": 50}' \
--use_ema \
--edm_schedule \
--eval_frequency=1 \
--compute_fid \
--fid_samples=500 \
--skewed_timesteps \
--use_wandb \
--wandb_project=flow_matching \
--output_dir=./output_dir/cifar10 \
--test_run

