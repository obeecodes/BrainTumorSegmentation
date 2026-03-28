import os
import json
import numpy as np
import nibabel as nib
import torch
from torch.utils.data import Dataset


class BraTSSliceDataset(Dataset):
    # preloads all volumes as float32 to avoid repeated disk reads

    def __init__(self, imageVolumes, labelVolumes, volumeIndices):
        # imageVolumes: list of all numpy arrays (shared reference)
        # labelVolumes: list of all numpy arrays (shared reference)
        # volumeIndices: which volumes belong to this split
        self.imageVolumes = imageVolumes
        self.labelVolumes = labelVolumes

        # build slice index
        self.sliceIndices = []
        for volIdx in volumeIndices:
            numSlices = imageVolumes[volIdx].shape[2]
            for s in range(numSlices):
                # skip empty slices
                if imageVolumes[volIdx][:, :, s, :].max() > 0:
                    self.sliceIndices.append((volIdx, s))

    def __len__(self):
        return len(self.sliceIndices)

    def __getitem__(self, idx):
        volIdx, sliceIdx = self.sliceIndices[idx]

        imgSlice = self.imageVolumes[volIdx][:, :, sliceIdx, :].transpose(2, 0, 1).copy()

        # z-score normalize each modality
        for ch in range(4):
            channel = imgSlice[ch]
            mask = channel > 0
            if mask.sum() > 0:
                mean = channel[mask].mean()
                std = channel[mask].std() + 1e-8
                imgSlice[ch] = np.where(mask, (channel - mean) / std, 0)

        lblSlice = self.labelVolumes[volIdx][:, :, sliceIdx].copy()

        return torch.from_numpy(imgSlice), torch.from_numpy(lblSlice)


def loadBraTSPaths(dataRoot):
    jsonPath = os.path.join(dataRoot, "dataset.json")
    with open(jsonPath, "r") as f:
        dataInfo = json.load(f)

    imageFiles = []
    labelFiles = []
    for entry in dataInfo["training"]:
        imgPath = os.path.join(dataRoot, entry["image"].lstrip("./"))
        lblPath = os.path.join(dataRoot, entry["label"].lstrip("./"))
        imageFiles.append(imgPath)
        labelFiles.append(lblPath)

    return imageFiles, labelFiles


def preloadVolumes(imageFiles, labelFiles):
    # load all volumes as float32 to save memory
    imageVolumes = []
    labelVolumes = []
    for i in range(len(imageFiles)):
        img = nib.load(imageFiles[i]).get_fdata(dtype=np.float32)
        lbl = nib.load(labelFiles[i]).get_fdata(dtype=np.float32).astype(np.int64)
        # remap label 4 -> 3
        lbl[lbl == 4] = 3
        imageVolumes.append(img)
        labelVolumes.append(lbl)
        if (i + 1) % 50 == 0:
            print("#   loaded %d / %d volumes" % (i + 1, len(imageFiles)))
    return imageVolumes, labelVolumes
