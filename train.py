import os
import sys
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.model_selection import KFold
import nibabel as nib

from model import UNet2D
from dataset import BraTSSliceDataset, loadBraTSPaths, preloadVolumes
from evaluate import computeVolumeMetrics, aggregateMetrics
from visualize import (visualizeSample, plotTrainingCurves,
                       plotDicePerFold)


def parseArgs():
    parser = argparse.ArgumentParser(description="2D U-Net BraTS Segmentation")
    parser.add_argument("--dataRoot", type=str, required=True)
    parser.add_argument("--outputDir", type=str, default="./output")
    parser.add_argument("--numEpochs", type=int, default=50)
    parser.add_argument("--batchSize", type=int, default=16)
    parser.add_argument("--learningRate", type=float, default=1e-4)
    parser.add_argument("--numWorkers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--numFolds", type=int, default=5)
    return parser.parse_args()


class DiceLoss(nn.Module):
    def __init__(self, numClasses=4, smooth=1e-5):
        super().__init__()
        self.numClasses = numClasses
        self.smooth = smooth

    def forward(self, logits, targets):
        probs = torch.softmax(logits, dim=1)
        targetsOneHot = torch.zeros_like(probs)
        targetsOneHot.scatter_(1, targets.unsqueeze(1), 1)
        dims = (0, 2, 3)
        intersection = (probs * targetsOneHot).sum(dim=dims)
        union = probs.sum(dim=dims) + targetsOneHot.sum(dim=dims)
        diceScore = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - diceScore[1:].mean()


class CombinedLoss(nn.Module):
    def __init__(self, numClasses=4, ceWeight=1.0, diceWeight=1.0):
        super().__init__()
        self.ce = nn.CrossEntropyLoss()
        self.dice = DiceLoss(numClasses=numClasses)
        self.ceWeight = ceWeight
        self.diceWeight = diceWeight

    def forward(self, logits, targets):
        return self.ceWeight * self.ce(logits, targets) + self.diceWeight * self.dice(logits, targets)


def trainOneEpoch(model, loader, criterion, optimizer, device, scaler):
    model.train()
    runningLoss = 0.0
    numBatches = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            outputs = model(images)
            loss = criterion(outputs, labels)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        runningLoss += loss.item()
        numBatches += 1
    return runningLoss / max(numBatches, 1)


def validateOneEpoch(model, loader, criterion, device):
    model.eval()
    runningLoss = 0.0
    numBatches = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                outputs = model(images)
                loss = criterion(outputs, labels)
            runningLoss += loss.item()
            numBatches += 1
    return runningLoss / max(numBatches, 1)


def predictVolume(model, imageVolume, device, batchSize=32):
    model.eval()
    h, w, d, _ = imageVolume.shape
    predVolume = np.zeros((h, w, d), dtype=np.int64)
    slices = []
    validIndices = []
    for s in range(d):
        sliceData = imageVolume[:, :, s, :]
        if sliceData.max() > 0:
            normalized = sliceData.transpose(2, 0, 1).copy()
            for ch in range(4):
                channel = normalized[ch]
                mask = channel > 0
                if mask.sum() > 0:
                    mean = channel[mask].mean()
                    std = channel[mask].std() + 1e-8
                    normalized[ch] = np.where(mask, (channel - mean) / std, 0)
            slices.append(normalized)
            validIndices.append(s)
    with torch.no_grad():
        for i in range(0, len(slices), batchSize):
            batch = np.stack(slices[i:i + batchSize])
            batchTensor = torch.from_numpy(batch).to(device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                outputs = model(batchTensor)
            preds = outputs.argmax(dim=1).cpu().numpy()
            for j, pred in enumerate(preds):
                predVolume[:, :, validIndices[i + j]] = pred
    return predVolume


def main():
    args = parseArgs()
    os.makedirs(args.outputDir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print("# using device: %s" % device)
    sys.stdout.flush()

    imageFiles, labelFiles = loadBraTSPaths(args.dataRoot)
    numVolumes = len(imageFiles)
    print("# found %d training volumes" % numVolumes)
    print("# preloading all volumes as float32...")
    sys.stdout.flush()

    imageVolumes, labelVolumes = preloadVolumes(imageFiles, labelFiles)
    print("# preloading complete")
    sys.stdout.flush()

    kf = KFold(n_splits=args.numFolds, shuffle=True, random_state=42)
    volumeIndices = np.arange(numVolumes)
    allFoldResults = []

    for foldIdx, (trainIdx, valIdx) in enumerate(kf.split(volumeIndices)):
        print("\n" + "=" * 60)
        print("# FOLD %d / %d" % (foldIdx + 1, args.numFolds))
        print("# train volumes: %d | val volumes: %d" % (len(trainIdx), len(valIdx)))
        print("=" * 60)
        sys.stdout.flush()

        foldDir = os.path.join(args.outputDir, "fold_%d" % (foldIdx + 1))
        os.makedirs(foldDir, exist_ok=True)

        trainDataset = BraTSSliceDataset(imageVolumes, labelVolumes, trainIdx)
        valDataset = BraTSSliceDataset(imageVolumes, labelVolumes, valIdx)

        print("# train slices: %d | val slices: %d" % (len(trainDataset), len(valDataset)))
        sys.stdout.flush()

        trainLoader = DataLoader(trainDataset, batch_size=args.batchSize,
                                 shuffle=True, num_workers=args.numWorkers,
                                 pin_memory=True, drop_last=True)
        valLoader = DataLoader(valDataset, batch_size=args.batchSize,
                               shuffle=False, num_workers=args.numWorkers,
                               pin_memory=True)

        model = UNet2D(inChannels=4, numClasses=4).to(device)
        criterion = CombinedLoss(numClasses=4, ceWeight=1.0, diceWeight=1.0)
        optimizer = optim.AdamW(model.parameters(), lr=args.learningRate,
                                weight_decay=1e-5)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.numEpochs)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

        numParams = sum(p.numel() for p in model.parameters())
        print("# model parameters: %d" % numParams)
        sys.stdout.flush()

        trainLosses = []
        valLosses = []
        bestValLoss = float("inf")

        for epoch in range(args.numEpochs):
            t0 = time.time()
            trainLoss = trainOneEpoch(model, trainLoader, criterion,
                                      optimizer, device, scaler)
            valLoss = validateOneEpoch(model, valLoader, criterion, device)
            scheduler.step()
            trainLosses.append(trainLoss)
            valLosses.append(valLoss)
            elapsed = time.time() - t0
            print("# epoch %d/%d | train_loss: %.4f | val_loss: %.4f | time: %.1fs"
                  % (epoch + 1, args.numEpochs, trainLoss, valLoss, elapsed))
            sys.stdout.flush()
            if valLoss < bestValLoss:
                bestValLoss = valLoss
                bestPath = os.path.join(foldDir, "best_model.pth")
                torch.save(model.state_dict(), bestPath)
                print("#   -> new best model saved (val_loss: %.4f)" % bestValLoss)
                sys.stdout.flush()

        plotTrainingCurves(trainLosses, valLosses,
                           savePath=os.path.join(foldDir, "loss_curves.png"))

        model.load_state_dict(torch.load(os.path.join(foldDir, "best_model.pth"),
                                          map_location=device))
        print("\n# evaluating fold %d on validation volumes..." % (foldIdx + 1))
        sys.stdout.flush()

        foldMetrics = []
        for i, vi in enumerate(valIdx):
            imgVol = imageVolumes[vi]
            gtVol = labelVolumes[vi]

            predVol = predictVolume(model, imgVol, device)
            metrics = computeVolumeMetrics(predVol, gtVol)
            foldMetrics.append(metrics)

            if i < 3:
                midSlice = imgVol.shape[2] // 2
                for s in range(midSlice - 20, midSlice + 20):
                    if s >= 0 and s < gtVol.shape[2] and gtVol[:, :, s].max() > 0:
                        midSlice = s
                        break
                imgSlice = imgVol[:, :, midSlice, :].transpose(2, 0, 1).copy()
                for ch in range(4):
                    channel = imgSlice[ch]
                    msk = channel > 0
                    if msk.sum() > 0:
                        mn = channel[msk].mean()
                        st = channel[msk].std() + 1e-8
                        imgSlice[ch] = np.where(msk, (channel - mn) / st, 0)
                visualizeSample(imgSlice,
                                gtVol[:, :, midSlice].astype(int),
                                predVol[:, :, midSlice],
                                savePath=os.path.join(foldDir, "vis_sample_%d.png" % i))

            if (i + 1) % 10 == 0:
                print("#   evaluated %d / %d volumes" % (i + 1, len(valIdx)))
                sys.stdout.flush()

        foldAvg = aggregateMetrics(foldMetrics)
        allFoldResults.append(foldAvg)
        print("\n# Fold %d Results:" % (foldIdx + 1))
        for region in ["ET", "TC", "WT"]:
            print("#   %s - Dice: %.4f +/- %.4f | HD95: %.2f +/- %.2f"
                  % (region,
                     foldAvg[region]["dice_mean"], foldAvg[region]["dice_std"],
                     foldAvg[region]["hd95_mean"], foldAvg[region]["hd95_std"]))
        sys.stdout.flush()

        del trainDataset, valDataset, trainLoader, valLoader, model
        torch.cuda.empty_cache()

    print("\n" + "=" * 60)
    print("# OVERALL 5-FOLD CROSS VALIDATION RESULTS")
    print("=" * 60)

    overallResults = {}
    for region in ["ET", "TC", "WT"]:
        diceMeans = [f[region]["dice_mean"] for f in allFoldResults]
        hdMeans = [f[region]["hd95_mean"] for f in allFoldResults]
        overallResults[region] = {
            "dice_mean": np.mean(diceMeans),
            "dice_std": np.std(diceMeans),
            "hd95_mean": np.mean(hdMeans),
            "hd95_std": np.std(hdMeans)
        }
        print("# %s - Dice: %.4f +/- %.4f | HD95: %.2f +/- %.2f"
              % (region,
                 overallResults[region]["dice_mean"],
                 overallResults[region]["dice_std"],
                 overallResults[region]["hd95_mean"],
                 overallResults[region]["hd95_std"]))

    resultsPath = os.path.join(args.outputDir, "results_summary.txt")
    with open(resultsPath, "w") as f:
        f.write("5-Fold Cross Validation Results\n")
        f.write("=" * 50 + "\n\n")
        f.write("%-6s %-12s %-12s %-12s %-12s %-12s %-12s\n"
                % ("Fold", "ET Dice", "ET HD95", "TC Dice", "TC HD95", "WT Dice", "WT HD95"))
        f.write("-" * 80 + "\n")
        for i, foldAvg in enumerate(allFoldResults):
            f.write("%-6d %-12.4f %-12.2f %-12.4f %-12.2f %-12.4f %-12.2f\n"
                    % (i + 1,
                       foldAvg["ET"]["dice_mean"], foldAvg["ET"]["hd95_mean"],
                       foldAvg["TC"]["dice_mean"], foldAvg["TC"]["hd95_mean"],
                       foldAvg["WT"]["dice_mean"], foldAvg["WT"]["hd95_mean"]))
        f.write("-" * 80 + "\n")
        f.write("%-6s %-12.4f %-12.2f %-12.4f %-12.2f %-12.4f %-12.2f\n"
                % ("Avg",
                   overallResults["ET"]["dice_mean"], overallResults["ET"]["hd95_mean"],
                   overallResults["TC"]["dice_mean"], overallResults["TC"]["hd95_mean"],
                   overallResults["WT"]["dice_mean"], overallResults["WT"]["hd95_mean"]))
    print("\n# results saved to: %s" % resultsPath)

    foldDicePlot = []
    for foldAvg in allFoldResults:
        foldDicePlot.append({
            "ET": {"dice": foldAvg["ET"]["dice_mean"]},
            "TC": {"dice": foldAvg["TC"]["dice_mean"]},
            "WT": {"dice": foldAvg["WT"]["dice_mean"]}
        })
    plotDicePerFold(foldDicePlot,
                    savePath=os.path.join(args.outputDir, "dice_per_fold.png"))
    print("# done!")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
