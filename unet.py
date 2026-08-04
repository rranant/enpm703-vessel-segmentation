"""
U-Net baseline architecture for retinal vessel segmentation (ENPM703 project).

Matches the spec from the milestone report:
- Encoder: 4 downsampling stages, double-conv blocks, channels 64/128/256/512
- Bottleneck: 1024 channels
- Decoder: symmetric, with skip connections concatenating encoder features
- Output: 1x1 conv + sigmoid -> per-pixel vessel probability

Input assumed: single-channel (green channel + CLAHE), 48x48 patches.
If the real preprocessing pipeline turns out to feed something different
(e.g. multiple channels, a different patch size), only `in_channels` below
and the dummy input in the sanity check need to change -- the architecture
itself doesn't care.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """(Conv2d -> BatchNorm -> ReLU) x 2 -- the basic block used throughout the U-Net."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, features=(64, 128, 256, 512)):
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Encoder (downsampling path)
        self.encoder_blocks = nn.ModuleList()
        ch = in_channels
        for f in features:
            self.encoder_blocks.append(DoubleConv(ch, f))
            ch = f

        # Bottleneck: 512 -> 1024 channels
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)

        # Decoder (upsampling path)
        self.upconvs = nn.ModuleList()
        self.decoder_blocks = nn.ModuleList()
        ch = features[-1] * 2
        for f in reversed(features):
            self.upconvs.append(nn.ConvTranspose2d(ch, f, kernel_size=2, stride=2))
            self.decoder_blocks.append(DoubleConv(f * 2, f))  # *2: concatenated with skip connection
            ch = f

        # Final 1x1 conv + sigmoid -> per-pixel vessel probability
        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x):
        skip_connections = []

        for block in self.encoder_blocks:
            x = block(x)
            skip_connections.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)

        skip_connections = skip_connections[::-1]  # reverse: deepest skip first

        for i in range(len(self.decoder_blocks)):
            x = self.upconvs[i](x)
            skip = skip_connections[i]
            if x.shape[2:] != skip.shape[2:]:
                # Safety net for odd input sizes that don't divide evenly by 16.
                # Shouldn't trigger for 48x48 (48 / 2^4 = 3, divides cleanly).
                x = F.interpolate(x, size=skip.shape[2:])
            x = torch.cat([skip, x], dim=1)
            x = self.decoder_blocks[i](x)

        return torch.sigmoid(self.final_conv(x))


if __name__ == "__main__":
    # Sanity check: does a forward pass run and produce the right shape?
    model = UNet(in_channels=1, out_channels=1)
    n_params = sum(p.numel() for p in model.parameters())

    dummy_input = torch.randn(4, 1, 48, 48)  # batch of 4, 1 channel, 48x48 patch
    output = model(dummy_input)

    print(f"Input shape:  {tuple(dummy_input.shape)}")
    print(f"Output shape: {tuple(output.shape)}")
    print(f"Output range: [{output.min().item():.4f}, {output.max().item():.4f}]")
    print(f"Parameters:   {n_params:,}")

    assert output.shape == dummy_input.shape, "Output shape doesn't match input!"
    assert 0.0 <= output.min() and output.max() <= 1.0, "Sigmoid output out of [0,1] range!"
    print("\nAll sanity checks passed.")
