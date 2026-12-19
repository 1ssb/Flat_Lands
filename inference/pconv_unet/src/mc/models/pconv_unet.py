"""PartialConv U-Net for map completion.

Mask convention: 1=known/valid, 0=hole/unobserved.
Every conv in encoder/decoder is PartialConv2d (mask-aware).
Masks propagate through the network: output mask pixel is 1 if any
input in the receptive field was known, else 0.

Model input contract (same as U-Net baseline):
    x = cat([Y_obs, M_unobs]) -> [B, 2, H, W]
    Model internally derives the partial-conv mask as (1 - M_unobs),
    replicated to match input channels.

Model output: logits [B, 1, H, W] (no activation).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple


class PartialConv2d(nn.Module):
    """Partial convolution with mask update.

    Given image x and binary mask m (1=known, 0=hole):
        1) Convolve (x * m) with learned weights W
        2) Re-normalize by sum(1)/sum(m_window) so known-pixel density
           doesn't bias the output magnitude
        3) Update mask: output pixel is 1 if ANY input in the window was known
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        bias: bool = True,
    ):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, bias=bias,
        )
        # Fixed all-ones kernel for mask convolution (not learned)
        self.register_buffer(
            'mask_kernel',
            torch.ones(1, in_channels, kernel_size, kernel_size),
        )
        self.sum1 = in_channels * kernel_size * kernel_size
        self.stride = stride
        self.padding = padding
        nn.init.xavier_uniform_(self.conv.weight)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x:    [B, C_in, H, W] feature map
            mask: [B, C_in, H, W] binary mask (1=known)
        Returns:
            out:         [B, C_out, H', W'] convolved features
            update_mask: [B, 1, H', W'] updated binary mask
        """
        with torch.no_grad():
            # How many known inputs fall into each output window
            mask_sum = F.conv2d(
                mask, self.mask_kernel,
                stride=self.stride, padding=self.padding,
            )  # [B, 1, H', W']
            # Ratio for re-normalization: sum(1) / sum(M)
            ratio = self.sum1 / (mask_sum + 1e-8)
            # Updated mask: 1 where any input in window was known
            update_mask = (mask_sum > 0).float()
            ratio = ratio * update_mask

        # Convolve masked input
        out = self.conv(x * mask)

        # Re-normalize and zero out fully-unknown positions
        if self.conv.bias is not None:
            bias = self.conv.bias.view(1, -1, 1, 1)
            out = (out - bias) * ratio + bias
            out = out * update_mask
        else:
            out = out * ratio

        return out, update_mask


class PConvDoubleConv(nn.Module):
    """Two PartialConv layers with GroupNorm + ReLU."""

    def __init__(self, in_channels: int, out_channels: int, num_groups: int = 8):
        super().__init__()
        ng = min(num_groups, out_channels)
        while out_channels % ng != 0:
            ng -= 1

        self.pconv1 = PartialConv2d(in_channels, out_channels, 3, 1, 1, bias=False)
        self.norm1 = nn.GroupNorm(ng, out_channels)
        self.relu1 = nn.ReLU(inplace=True)

        self.pconv2 = PartialConv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.norm2 = nn.GroupNorm(ng, out_channels)
        self.relu2 = nn.ReLU(inplace=True)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x, mask = self.pconv1(x, mask)
        x = self.relu1(self.norm1(x))
        # Expand mask to match feature channels for next pconv
        mask = mask.expand_as(x)
        x, mask = self.pconv2(x, mask)
        x = self.relu2(self.norm2(x))
        return x, mask


class PConvDown(nn.Module):
    """Downsample with MaxPool then PConvDoubleConv."""

    def __init__(self, in_channels: int, out_channels: int, num_groups: int = 8):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = PConvDoubleConv(in_channels, out_channels, num_groups)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.pool(x)
        # Pool mask with max-pool (preserves 1 if any known)
        mask_1ch = mask[:, :1]
        mask_1ch = self.pool(mask_1ch)
        mask = mask_1ch.expand(-1, x.shape[1], -1, -1)
        x, mask = self.conv(x, mask)
        return x, mask


class PConvUp(nn.Module):
    """Upsample + skip concat (features AND masks) then PConvDoubleConv."""

    def __init__(self, in_channels: int, out_channels: int, num_groups: int = 8):
        super().__init__()
        self.conv = PConvDoubleConv(in_channels, out_channels, num_groups)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        skip_x: torch.Tensor,
        skip_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Nearest-neighbor upsample
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        mask_1ch = mask[:, :1]
        mask_1ch = F.interpolate(mask_1ch, scale_factor=2, mode='nearest')

        # Handle size mismatch
        diffH = skip_x.size(2) - x.size(2)
        diffW = skip_x.size(3) - x.size(3)
        if diffH != 0 or diffW != 0:
            x = F.pad(x, [diffW // 2, diffW - diffW // 2,
                          diffH // 2, diffH - diffH // 2])
            mask_1ch = F.pad(mask_1ch, [diffW // 2, diffW - diffW // 2,
                                        diffH // 2, diffH - diffH // 2])

        # Concat features and masks channel-wise
        x = torch.cat([skip_x, x], dim=1)
        skip_mask_1ch = skip_mask[:, :1]
        # Combine masks: union (either side known -> known)
        combined_mask_1ch = torch.max(mask_1ch, skip_mask_1ch)
        mask = combined_mask_1ch.expand(-1, x.shape[1], -1, -1)

        x, mask = self.conv(x, mask)
        return x, mask


class PartialConvUNet(nn.Module):
    """PartialConv U-Net for binary map completion.

    Same depth/width structure as the vanilla U-Net baseline:
    features=[32, 64, 128, 256] by default.

    Input:  [B, 2, H, W]  = cat([Y_obs, M_unobs])
    Output: [B, 1, H, W]  logits (no sigmoid)

    Internally derives mask = (1 - M_unobs) replicated to C_in channels.
    """

    def __init__(
        self,
        in_channels: int = 2,
        out_channels: int = 1,
        features: List[int] = None,
        num_groups: int = 8,
    ):
        super().__init__()
        if features is None:
            features = [32, 64, 128, 256]

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.features = features

        # Encoder
        self.inc = PConvDoubleConv(in_channels, features[0], num_groups)
        self.downs = nn.ModuleList()
        for i in range(len(features) - 1):
            self.downs.append(PConvDown(features[i], features[i + 1], num_groups))

        # Decoder
        self.ups = nn.ModuleList()
        for i in range(len(features) - 1, 0, -1):
            # skip channels + upsampled channels
            self.ups.append(PConvUp(features[i] + features[i - 1], features[i - 1], num_groups))

        # 1x1 output (standard conv, mask is ~all 1 by this point)
        self.outc = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, 2, H, W]  cat([Y_obs, M_unobs])
        Returns:
            logits: [B, 1, H, W]
        """
        # Derive partial-conv mask: 1=known, 0=hole
        # M_unobs is channel 1; known mask = 1 - M_unobs
        m_unobs = x[:, 1:2]  # [B, 1, H, W]
        known_mask = 1.0 - m_unobs  # [B, 1, H, W]

        # Replicate mask to match input channels
        mask = known_mask.expand(-1, self.in_channels, -1, -1)  # [B, 2, H, W]

        # Encoder with skip connections
        skips_x = []
        skips_m = []

        x, mask = self.inc(x, mask)
        skips_x.append(x)
        skips_m.append(mask)

        for down in self.downs:
            x, mask = down(x, mask)
            skips_x.append(x)
            skips_m.append(mask)

        # Remove bottleneck from skips
        skips_x = skips_x[:-1]
        skips_m = skips_m[:-1]

        # Decoder
        for i, up in enumerate(self.ups):
            x, mask = up(x, mask, skips_x[-(i + 1)], skips_m[-(i + 1)])

        # Output logits (standard 1x1 conv)
        logits = self.outc(x)
        return logits


def create_pconv_unet(config: dict) -> PartialConvUNet:
    """Create PartialConv U-Net model from config."""
    model_cfg = config.get('model', {})
    return PartialConvUNet(
        in_channels=model_cfg.get('in_channels', 2),
        out_channels=model_cfg.get('out_channels', 1),
        features=model_cfg.get('features', [32, 64, 128, 256]),
        num_groups=model_cfg.get('num_groups', 8),
    )


if __name__ == '__main__':
    model = PartialConvUNet(in_channels=2, out_channels=1, features=[32, 64, 128, 256])
    x = torch.randn(2, 2, 256, 256)
    # Make channel 1 a valid binary mask
    x[:, 1:2] = (torch.rand(2, 1, 256, 256) > 0.5).float()
    y = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
