import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


# color map for tumor regions (remapped labels)
# 0=background (black), 1=NCR/NET (red), 2=ED (green), 3=ET (yellow)
LABEL_COLORS = {
    0: [0, 0, 0],
    1: [255, 0, 0],
    2: [0, 255, 0],
    3: [255, 255, 0]
}

LABEL_NAMES = {
    0: "Background",
    1: "NCR/NET",
    2: "Edema",
    3: "Enhancing"
}


def labelToRGB(labelSlice):
    # convert a label map to an RGB image for visualization
    h, w = labelSlice.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for labelVal, color in LABEL_COLORS.items():
        mask = (labelSlice == labelVal)
        rgb[mask] = color
    return rgb


def visualizeSample(imgSlice, gtSlice, predSlice=None, savePath=None):
    # visualize MRI slice with ground truth and optional prediction
    # imgSlice: (4, H, W) - 4 modalities
    # gtSlice: (H, W) - ground truth labels
    # predSlice: (H, W) - predicted labels (optional)

    numCols = 6 if predSlice is not None else 5
    fig, axes = plt.subplots(1, numCols, figsize=(numCols * 3, 3))

    modalityNames = ["FLAIR", "T1", "T1ce", "T2"]
    for i in range(4):
        axes[i].imshow(imgSlice[i], cmap="gray")
        axes[i].set_title(modalityNames[i], fontsize=10)
        axes[i].axis("off")

    # ground truth overlay
    gtRGB = labelToRGB(gtSlice)
    axes[4].imshow(imgSlice[0], cmap="gray", alpha=0.5)
    axes[4].imshow(gtRGB, alpha=0.5)
    axes[4].set_title("GT", fontsize=10)
    axes[4].axis("off")

    if predSlice is not None:
        predRGB = labelToRGB(predSlice)
        axes[5].imshow(imgSlice[0], cmap="gray", alpha=0.5)
        axes[5].imshow(predRGB, alpha=0.5)
        axes[5].set_title("Prediction", fontsize=10)
        axes[5].axis("off")

    # add legend
    patches = [mpatches.Patch(color=np.array(c) / 255.0, label=LABEL_NAMES[k])
               for k, c in LABEL_COLORS.items() if k > 0]
    fig.legend(handles=patches, loc="lower center", ncol=3, fontsize=8)

    plt.tight_layout()
    if savePath:
        plt.savefig(savePath, dpi=150, bbox_inches="tight")
        print("# saved visualization: %s" % savePath)
    plt.close()


def plotTrainingCurves(trainLosses, valLosses, savePath=None):
    # plot training vs validation loss curves
    fig, ax = plt.subplots(figsize=(8, 5))
    epochs = range(1, len(trainLosses) + 1)
    ax.plot(epochs, trainLosses, "b-", label="Train Loss")
    ax.plot(epochs, valLosses, "r-", label="Val Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training vs Validation Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if savePath:
        plt.savefig(savePath, dpi=150, bbox_inches="tight")
        print("# saved loss curves: %s" % savePath)
    plt.close()


def plotDicePerFold(foldResults, savePath=None):
    # bar chart of dice scores per fold for ET, TC, WT
    numFolds = len(foldResults)
    foldLabels = ["Fold %d" % (i + 1) for i in range(numFolds)]
    x = np.arange(numFolds)
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5))

    for idx, region in enumerate(["ET", "TC", "WT"]):
        values = [f[region]["dice"] for f in foldResults]
        ax.bar(x + idx * width, values, width, label=region)

    ax.set_xlabel("Fold")
    ax.set_ylabel("Dice Score")
    ax.set_title("Dice Score per Fold and Region")
    ax.set_xticks(x + width)
    ax.set_xticklabels(foldLabels)
    ax.legend()
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    if savePath:
        plt.savefig(savePath, dpi=150, bbox_inches="tight")
        print("# saved dice per fold: %s" % savePath)
    plt.close()
