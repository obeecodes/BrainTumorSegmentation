import numpy as np
from medpy.metric.binary import hd95 as computeHD95
from medpy.metric.binary import dc as computeDice


def computeMetrics(prediction, groundTruth):
    # compute Dice score and HD95 for three tumor regions
    # prediction: (H, W) or (H, W, D) with remapped labels 0,1,2,3
    # groundTruth: same shape with remapped labels 0,1,2,3
    #
    # regions:
    #   ET (enhancing tumor): label 3 (originally label 4)
    #   TC (tumor core): labels 1 and 3 (originally 1 and 4)
    #   WT (whole tumor): labels 1, 2, and 3 (originally 1, 2, and 4)

    results = {}

    # build binary masks for each region
    predET = (prediction == 3).astype(np.uint8)
    gtET = (groundTruth == 3).astype(np.uint8)

    predTC = np.isin(prediction, [1, 3]).astype(np.uint8)
    gtTC = np.isin(groundTruth, [1, 3]).astype(np.uint8)

    predWT = np.isin(prediction, [1, 2, 3]).astype(np.uint8)
    gtWT = np.isin(groundTruth, [1, 2, 3]).astype(np.uint8)

    for regionName, predMask, gtMask in [("ET", predET, gtET),
                                          ("TC", predTC, gtTC),
                                          ("WT", predWT, gtWT)]:
        # dice score
        if gtMask.sum() == 0 and predMask.sum() == 0:
            dice = 1.0
        elif gtMask.sum() == 0 or predMask.sum() == 0:
            dice = 0.0
        else:
            dice = computeDice(predMask, gtMask)

        # hausdorff distance 95th percentile
        if gtMask.sum() == 0 and predMask.sum() == 0:
            hd = 0.0
        elif gtMask.sum() == 0 or predMask.sum() == 0:
            hd = 373.13  # max possible distance for 240x240 volume (diagonal)
        else:
            try:
                hd = computeHD95(predMask, gtMask)
            except Exception:
                hd = 373.13

        results[regionName] = {"dice": dice, "hd95": hd}

    return results


def computeVolumeMetrics(predVolume, gtVolume):
    # compute metrics over a full 3D volume
    # predVolume: (H, W, D) with remapped labels
    # gtVolume: (H, W, D) with remapped labels
    return computeMetrics(predVolume, gtVolume)


def aggregateMetrics(metricsList):
    # average metrics across multiple volumes
    # metricsList: list of dicts from computeMetrics

    avgResults = {}
    for region in ["ET", "TC", "WT"]:
        diceValues = [m[region]["dice"] for m in metricsList]
        hdValues = [m[region]["hd95"] for m in metricsList]
        avgResults[region] = {
            "dice_mean": np.mean(diceValues),
            "dice_std": np.std(diceValues),
            "hd95_mean": np.mean(hdValues),
            "hd95_std": np.std(hdValues)
        }
    return avgResults
