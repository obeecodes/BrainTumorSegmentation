import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    # two consecutive conv-batchnorm-relu blocks

    def __init__(self, inChannels, outChannels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(inChannels, outChannels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(outChannels),
            nn.ReLU(inplace=True),
            nn.Conv2d(outChannels, outChannels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(outChannels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class UNet2D(nn.Module):
    # standard 2D U-Net for semantic segmentation
    # encoder: 4 downsampling stages with max pooling
    # decoder: 4 upsampling stages with skip connections
    # input: (B, inChannels, H, W)
    # output: (B, numClasses, H, W)

    def __init__(self, inChannels=4, numClasses=4, features=[64, 128, 256, 512]):
        super().__init__()

        self.encoders = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # encoder path
        for f in features:
            self.encoders.append(DoubleConv(inChannels, f))
            inChannels = f

        # bottleneck
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)

        # decoder path
        for f in reversed(features):
            self.decoders.append(nn.ConvTranspose2d(f * 2, f, kernel_size=2, stride=2))
            self.decoders.append(DoubleConv(f * 2, f))

        # final 1x1 conv to map to class logits
        self.finalConv = nn.Conv2d(features[0], numClasses, kernel_size=1)

    def forward(self, x):
        skipConnections = []

        # pad input to be divisible by 16 (4 pooling layers)
        h, w = x.shape[2], x.shape[3]
        padH = (16 - h % 16) % 16
        padW = (16 - w % 16) % 16
        if padH > 0 or padW > 0:
            x = nn.functional.pad(x, [0, padW, 0, padH])

        # encoder
        for encoder in self.encoders:
            x = encoder(x)
            skipConnections.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)

        # decoder
        skipConnections = skipConnections[::-1]
        for idx in range(0, len(self.decoders), 2):
            x = self.decoders[idx](x)       # upsample
            skip = skipConnections[idx // 2]

            # handle size mismatch from padding
            if x.shape != skip.shape:
                x = nn.functional.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=True)

            x = torch.cat([skip, x], dim=1)  # concatenate skip connection
            x = self.decoders[idx + 1](x)    # double conv

        out = self.finalConv(x)

        # crop back to original size
        if padH > 0 or padW > 0:
            out = out[:, :, :h, :w]

        return out
