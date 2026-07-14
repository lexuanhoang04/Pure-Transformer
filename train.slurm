#!/bin/bash --login
#SBATCH --job-name=pure_transformer
#SBATCH --partition=general-long-gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/train_%j.out
#SBATCH --error=logs/train_%j.err

mkdir -p logs

module reset

source /mnt/ffs24/home/lehoang2/project/pure_transformer/pure_trans/bin/activate

cd /mnt/ffs24/home/lehoang2/project/pure_transformer

python train.py
