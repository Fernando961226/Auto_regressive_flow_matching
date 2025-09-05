# Image Example

This directory contains code for training image generation models using flow matching. It supports both local training and distributed training on a SLURM cluster.

## File Descriptions

*   `README.md`: The original README file for this example.
*   `submitit_train.py`: This script is used to launch distributed training jobs on a SLURM cluster using the `submitit` library. It parses arguments related to SLURM job submission and then calls `train.py`.
*   `train.py`: This script contains the main training and evaluation logic for the image generation models. It handles dataset loading, model initialization, training loop, and evaluation.
*   `train_arg_parser.py`: This file defines and parses all the command-line arguments specific to the training process, such as model hyperparameters, dataset options, and evaluation settings.

## Training Instructions

### 1. Set up the virtual environment

First, set up the virtual environment by following the steps in the repository's `README.md`. Then,

```bash
conda activate flow_matching

cd examples/image
pip install -r requirements.txt
```

### 2. Local Training

#### Test Run (one step of training and evaluation)

```bash
python train.py --data_path=./data/image_generation --test_run
```

#### Full Local Training

To run full training locally, you would typically remove the `--test_run` flag and specify your desired arguments.

```bash
python train.py --data_path=./data/image_generation --epochs 100 --batch_size 32
```

#### CIFAR-10 Training

To train on the CIFAR-10 dataset locally, you can use the following command. The dataset will be downloaded to the specified `data_path`.

```bash
python train.py \
--dataset=cifar10 \
--data_path=./data/cifar10_data \
--batch_size=64 \
--epochs=3000 \
--class_drop_prob=1.0 \
--cfg_scale=0.0 \
--compute_fid \
--ode_method heun2 \
--ode_options '{"nfe": 50}' \
--use_ema \
--edm_schedule \
--skewed_timesteps
```

### 3. Launch Training on a SLURM Cluster

To launch training on a SLURM cluster, use the `submitit_train.py` script. This script will handle the job submission and resource allocation on the cluster.

```bash
python submitit_train.py --data_path=./data/image_generation
```

### 4. Evaluate the Model

To evaluate a trained model, use the `--eval_only` flag and provide the path to your checkpoint. You can also compute FID by adding the `--compute_fid` flag.

```bash
python submitit_train.py --data_path=./data/image_generation --resume=./output_dir/checkpoint-899.pth --compute_fid --eval_only
```

## Arguments

### Arguments from `train_arg_parser.py`

*   `--batch_size` (int, default=32): Batch size per GPU (effective batch size is `batch_size * accum_iter * # gpus`).
*   `--epochs` (int, default=921): Number of training epochs.
*   `--accum_iter` (int, default=1): Accumulate gradient iterations (for increasing the effective batch size under memory constraints).

*   `--lr` (float, default=0.0001): Absolute learning rate.
*   `--optimizer_betas` (list of floats, default=[0.9, 0.95]): Beta values for the AdamW optimizer.
*   `--decay_lr` (store_true): Adds a linear decay to the learning rate during training.
*   `--class_drop_prob` (float, default=0.2): Probability to drop conditioning during training.
*   `--skewed_timesteps` (store_true): Use skewed timestep sampling proposed in the EDM paper.
*   `--edm_schedule` (store_true): Use the alternative time discretization during sampling proposed in the EDM paper.
*   `--use_ema` (store_true): When evaluating, use the model Exponential Moving Average weights.

*   `--dataset` (str, default='imagenet', choices=['imagenet', 'cifar10']): Dataset to use.
*   `--data_path` (str, default='./data/image_generation'): Root folder for the dataset (e.g., ImageNet root with train, val, and test subfolders).

*   `--output_dir` (str, default='./output_dir'): Path where to save model checkpoints and logs. Leave empty for no saving.
*   `--ode_method` (str, default='midpoint', choices=['midpoint', 'dopri5', 'heun2', ... 'edm_heun']): ODE solver used to generate samples.
*   `--ode_options` (json, default='{"step_size": 0.01}'): ODE solver options in JSON format (e.g., `{"step_size": 0.01}` for midpoint solver).
*   `--sym` (float, default=0.0): Symmetric term for sampling the discrete flow.
*   `--temp` (float, default=1.0): Temperature for sampling the discrete flow.
*   `--sym_func` (store_true): Use a fixed function for the symmetric term in the discrete flow.
*   `--sampling_dtype` (str, default='float32', choices=['float32', 'float64']): Solver data type for sampling the discrete flow.
*   `--cfg_scale` (float, default=0.2): Classifier-free guidance scale for generating samples.
*   `--fid_samples` (int, default=50000): Number of synthetic samples for FID evaluations.
*   `--device` (str, default='cuda'): Device to use for training/testing (e.g., 'cuda' or 'cpu').
*   `--seed` (int, default=0): Random seed for reproducibility.
*   `--resume` (str, default=''): Path to a checkpoint to resume training or evaluation from.

*   `--start_epoch` (int, default=0): Starting epoch number (used when resuming from a checkpoint).
*   `--eval_only` (store_true): If set, only runs evaluation and skips training.
*   `--eval_frequency` (int, default=50): Frequency (in number of epochs) for running FID evaluation. Set to -1 to never run evaluation.
*   `--compute_fid` (store_true): Whether to compute FID in the evaluation loop.
*   `--save_fid_samples` (store_true): Save all samples generated for FID computation.
*   `--num_workers` (int, default=10): Number of worker processes for data loading.
*   `--pin_mem` (store_true, default=True): Pin CPU memory in DataLoader for more efficient transfer to GPU. Use `--no_pin_mem` to disable.

*   `--world_size` (int, default=1): Number of distributed processes.
*   `--local_rank` (int, default=-1): Local rank of the current process in distributed training.
*   `--dist_on_itp` (store_true): (Distributed training specific)
*   `--dist_url` (str, default='env://'): URL used to set up distributed training.
*   `--test_run` (store_true): Only run one batch of training and evaluation.
*   `--discrete_flow_matching` (store_true): Train discrete flow matching model.
*   `--discrete_fm_steps` (int, default=1024): Number of sampling steps for discrete flow matching.

### Arguments from `submitit_train.py`

These arguments are specific to launching jobs on a SLURM cluster using `submitit`. They are passed in addition to the `train.py` arguments.

*   `--ngpus` (int, default=8): Number of GPUs to request on each node.
*   `--nodes` (int, default=8): Number of nodes to request.
*   `--timeout` (int, default=4320): Duration of the job in minutes.
*   `--job_dir` (str, default=''): Job directory. Leave empty for automatic generation (e.g., `shared_dir/USER/experiments/%j`).
*   `--shared_dir` (str, default='/checkpoint'): Directory shared among the nodes. A directory named `USER/experiments` is created under `shared_dir` to coordinate distributed mode.

*   `--partition` (str, default='learnlab'): SLURM partition where to submit the job.
*   `--constraint` (str, default=''): SLURM constraint (e.g., `ampere80gb` for A100s or `volta32gb` for V100s).
*   `--comment` (str, default=''): Comment to pass to the SLURM scheduler.
*   `--qos` (str, default=''): SLURM Quality of Service.
*   `--account` (str, default=''): SLURM account.
*   `--exclude` (str, default=''): Exclude certain nodes from the SLURM job (comma-separated list of node names).

## Results
| Data                  | Model type                       | Epochs | FID  | Command                                                                                                                                                                                                                                                                                                                                                   |
|-----------------------|----------------------------------|-------|------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Cifar10               | Unconditional UNet               | 1800  | 2.07 | `python submitit_train.py \`<br>`--dataset=cifar10 \`<br>`--batch_size=64 \`<br>`--nodes=1 \`<br>`--accum_iter=1 \`<br>`--eval_frequency=100 \`<br>`--epochs=3000 \`<br>`--class_drop_prob=1.0 \`<br>`--cfg_scale=0.0 \`<br>`--ode_method heun2 \`<br>`--ode_options '{"nfe": 50}' \`<br>`--use_ema \`<br>`--edm_schedule \`<br>`--skewed_timesteps` |
| ImageNet32 (Blurred)  | Class conditional Unet           | 900   | 1.14 | `export IMAGENET_RES=32 \`<br>`python submitit_train.py \`<br>`--data_path=${IMAGENET_DIR}train_blurred_$IMAGENET_RES/box/ \`<br>`--batch_size=32 \`<br>`--nodes=8 \`<br>`--accum_iter=1 \`<br>`--eval_frequency=100 \`<br>`--decay_lr \`<br>`--compute_fid \`<br>`--ode_method dopri5 \`<br>`--ode_options '{"atol": 1e-5, "rtol":1e-5}'` |
| ImageNet64 (Blurred)  | Class conditional Unet           | 900   | 1.64 | `export IMAGENET_RES=64 \`<br>`python submitit_train.py \`<br>`--data_path=${IMAGENET_DIR}train_blurred_$IMAGENET_RES/box/ \`<br>`--batch_size=32 \`<br>`--nodes=8 \`<br>`--accum_iter=1 \`<br>`--eval_frequency=100 \`<br>`--decay_lr \`<br>`--compute_fid \`<br>`--ode_method dopri5 \`<br>`--ode_options '{"atol": 1e-5, "rtol":1e-5}'` |
| Cifar10 (Discrete Flow) | Unconditional Unet           | 2500   | 3.58 | `python submitit_train.py \`<br>`--dataset=cifar10 \`<br>`--nodes=1 \`<br>`--discrete_flow_matching \`<br>`--batch_size=32 \`<br>`--accum_iter=1 \`<br>`--cfg_scale=0.0 \`<br>`--use_ema \`<br>`--epochs=3000 \`<br>`--class_drop_prob=1.0 \`<br>`--compute_fid \`<br>`--sym_func` |



## Acknowledgements

This example partially use code from:
- [Guided diffusion](https://github.com/openai/guided-diffusion/)
- [ConvNext](https://github.com/facebookresearch/ConvNeXt)

## License

The majority of the code in this example is licensed under CC-BY-NC, however portions of the project are available under separate license terms: 
- The UNet model is under MIT license.
- The distributed computing and the grad scaler code is under MIT license.

## Citations

Deng, Jia, et al. "Imagenet: A large-scale hierarchical image database." 2009 IEEE conference on computer vision and pattern recognition. Ieee, 2009.

Karras, Tero, et al. "Elucidating the design space of diffusion-based generative models." Advances in neural information processing systems 35 (2022): 26565-26577.

Ronneberger, Olaf, Philipp Fischer, and Thomas Brox. "U-net: Convolutional networks for biomedical image segmentation." Medical image computing and computer-assisted intervention–MICCAI 2015: 18th international conference, Munich, Germany, October 5-9, 2015, proceedings, part III 18. Springer International Publishing, 2015.
