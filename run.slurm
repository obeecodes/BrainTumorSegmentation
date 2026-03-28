#!/bin/bash
#SBATCH --job-name=brats_unet
#SBATCH --output=brats_%j.out
#SBATCH --error=brats_%j.err
#SBATCH --partition=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00

module load anaconda/anaconda-2024.10
module load cuda/cuda-12.1.0
conda activate brats

DATA_ROOT="$HOME/cap5516/assign2/data/Task01_BrainTumour"
OUTPUT_DIR="$HOME/cap5516/assign2/output"

python train.py \
    --dataRoot "$DATA_ROOT" \
    --outputDir "$OUTPUT_DIR" \
    --numEpochs 50 \
    --batchSize 16 \
    --learningRate 1e-4 \
    --numWorkers 4 \
    --device cuda \
    --numFolds 5
