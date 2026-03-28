# Brain Tumor Segmentation with 2D U-Net

CAP 5516 Medical Image Computing, Programming Assignment 2

## Overview

This project implements a 2D U-Net for brain tumor segmentation on the BraTS dataset (Task01_BrainTumour). The model processes MRI volumes slice by slice using all four modalities (FLAIR, T1, T1ce, T2) as input channels and predicts segmentation masks for three evaluation regions: enhancing tumor (ET), tumor core (TC), and whole tumor (WT). Performance is evaluated using 5-fold cross validation with Dice score and Hausdorff distance (95th percentile).

## Requirements

    pip install torch torchvision nibabel medpy scikit-learn matplotlib numpy

## Dataset

Download Task01_BrainTumour.tar from:
https://drive.google.com/drive/folders/1HqEgzS8BV2c7xYNrZdEAnrHk7osJJ--2

## Usage

    python train.py --dataRoot /path/to/Task01_BrainTumour --outputDir ./output --numEpochs 50 --batchSize 16 --learningRate 1e-4 --device cuda

## Code Structure

| File | Description |
|------|-------------|
| train.py | Main entry point with 5-fold CV, training loop, volume inference |
| model.py | 2D U-Net architecture |
| dataset.py | BraTS NIfTI loader, 2D slice extraction, normalization |
| evaluate.py | Dice score and HD95 for ET, TC, WT using medpy |
| visualize.py | MRI/mask overlays, loss curves, Dice bar charts |
| run.slurm | SLURM submission script for UCF HPC |
