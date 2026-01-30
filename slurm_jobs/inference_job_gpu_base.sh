#!/bin/bash
#SBATCH --job-name=inference_job_gpu_base
#SBATCH --output=run_output/inference_medium_base_%j.txt
#SBATCH --partition=tue.gpu.q         # Choose a partition that has GPUs
#SBATCH --time=3:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=2G
#SBATCH --gpus=1

set -euo pipefail

module purge
module load Python/3.10.4-GCCcore-11.3.0
module load CUDA/11.8.0
source $HOME/ondemand/Research_in_Action/venv_rf_detr/bin/activate

nvidia-smi
echo $CUDA_VISIBLE_DEVICES

# 1) Ensure dataset path is correct on the compute node
export RFDETR_DATASET_DIR="$HOME/datasets"

# 2) Setting to deal with DDP on the cluster + when using a single GPU
export MASTER_ADDR=$(hostname)
export MASTER_PORT=$((29500 + (${SLURM_JOB_ID} % 1000)))
export WORLD_SIZE=$SLURM_NTASKS
export RANK=$SLURM_PROCID
export LOCAL_RANK=$SLURM_LOCALID

python -u $HOME/ondemand/Research_in_Action/running_training_scripts/local_inference_test.py
