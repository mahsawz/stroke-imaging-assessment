"""Neural network architectures.

U-Net (Ronneberger et al., 2015) in a few lines:
  * ENCODER (left side of the "U"): conv blocks + downsampling. Each step halves the
    image size and doubles the number of feature channels, so the network sees more
    and more context ("this is the left hemisphere, near the ventricle").
  * DECODER (right side): upsampling back to full resolution.
  * SKIP CONNECTIONS: each decoder step also receives the encoder features of the same
    size, which carry the fine detail (exact lesion borders) lost by downsampling.
  * Final 1x1 conv: one number per pixel = "lesion score" (logit). sigmoid -> probability.
"""
import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """(3x3 conv -> BatchNorm -> ReLU) x 2: the basic building block."""

    def __init__(self, c_in, c_out, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout) if dropout else nn.Identity(),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UNet2D(nn.Module):
    """2D U-Net. in_ch=2 (DWI, ADC), out_ch=1 (lesion logit), 4 down-sampling steps.

    With base=32 the channel widths are 32-64-128-256-512 and the model has ~7.8M
    parameters. Input height/width must be divisible by 16 (we use 128x128).
    """

    def __init__(self, in_ch=2, out_ch=1, base=32, depth=4, dropout=0.1):
        super().__init__()
        chs = [base * 2**i for i in range(depth + 1)]  # e.g. [32, 64, 128, 256, 512]
        self.downs = nn.ModuleList()
        c = in_ch
        for ch in chs[:-1]:
            self.downs.append(ConvBlock(c, ch))
            c = ch
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(chs[-2], chs[-1], dropout=dropout)
        self.ups, self.dec = nn.ModuleList(), nn.ModuleList()
        for ch in reversed(chs[:-1]):
            self.ups.append(nn.ConvTranspose2d(ch * 2, ch, 2, stride=2))  # learnable upsampling x2
            self.dec.append(ConvBlock(ch * 2, ch))  # *2 because skip features are concatenated
        self.head = nn.Conv2d(chs[0], out_ch, 1)

    def forward(self, x):
        skips = []
        for block in self.downs:
            x = block(x)
            skips.append(x)  # keep for the skip connection
            x = self.pool(x)
        x = self.bottleneck(x)
        for up, block, skip in zip(self.ups, self.dec, reversed(skips)):
            x = up(x)
            x = block(torch.cat([x, skip], dim=1))
        return self.head(x)
