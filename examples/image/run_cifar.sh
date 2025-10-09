#!/bin/bash
export CUDA_VISIBLE_DEVICES=0

# torchrun --standalone --nproc_per_node=3 train.py \

python train.py \
--dataset=cifar10 \
--model_type=ARDiT \
--data_path=./data/cifar10_data \
--batch_size=512 \
--epochs=3000 \
--class_drop_prob=1.0 \
--cfg_scale=0.0 \
--compute_fid \
--ode_method euler \
--ode_options '{"step_size": 0.05, "strategy": "autoregressive"}' \
--use_ema \
--eval_frequency=100 \
--compute_fid \
--use_wandb \
--wandb_project=flow_matching \
--output_dir=./output_dir/cifar10 \


