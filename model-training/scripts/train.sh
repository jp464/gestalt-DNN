#!/bin/bash
#SBATCH --partition=gpu4_short
#SBATCH --nodes=1
#SBATCH --tasks-per-node=2
#SBATCH --cpus-per-task=1
#SBATCH --time=02:00:00
#SBATCH --mem-per-cpu=4G
#SBATCH --gres=gpu:2
#SBATCH --job-name=gpu_test
#SBATCH --output=logs/job_%j.out
#SBATCH --error=logs/job_%j.err

module load anaconda3/gpu/2025.06

echo "Job started at: $(date)"
echo "Running on node: $(hostname)"
echo "CUDA_VISIBLE_DEVICES = $CUDA_VISIBLE_DEVICES"
echo "SLURM_JOB_GPUS = $SLURM_JOB_GPUS"
echo ""

nvidia-smi

python train.py --batch-size 128 --epochs 100 

echo "Job finished at: $(date)"
