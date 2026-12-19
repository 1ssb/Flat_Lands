"""U-Net model with GroupNorm for map completion."""
import torch
import torch.nn as nn
from typing import List


class DoubleConv(nn.Module):
    """Double convolution block with GroupNorm."""
    
    def __init__(self, in_channels: int, out_channels: int, num_groups: int = 8):
        super().__init__()
        # Ensure num_groups divides out_channels
        num_groups = min(num_groups, out_channels)
        while out_channels % num_groups != 0:
            num_groups -= 1
        
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups, out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups, out_channels),
            nn.ReLU(inplace=True),
        )
    
    def forward(self, x):
        return self.conv(x)


class Down(nn.Module):
    """Downscaling block with maxpool then double conv."""
    
    def __init__(self, in_channels: int, out_channels: int, num_groups: int = 8):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels, num_groups)
        )
    
    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """Upscaling block with transposed conv and double conv."""
    
    def __init__(self, in_channels: int, out_channels: int, num_groups: int = 8):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels, num_groups)
    
    def forward(self, x1, x2):
        x1 = self.up(x1)
        
        # Handle size mismatch if needed
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        
        x1 = nn.functional.pad(x1, [diffX // 2, diffX - diffX // 2,
                                     diffY // 2, diffY - diffY // 2])
        
        # Concatenate skip connection
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    """
    U-Net architecture with GroupNorm for stability with small batches.
    
    Args:
        in_channels: Number of input channels (Y_obs + M_unobs = 2)
        out_channels: Number of output channels (1 for binary classification)
        features: List of feature channels at each depth [32, 64, 128, 256]
        num_groups: Number of groups for GroupNorm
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
        
        # Initial convolution
        self.inc = DoubleConv(in_channels, features[0], num_groups)
        
        # Downsampling path
        self.downs = nn.ModuleList()
        for i in range(len(features) - 1):
            self.downs.append(Down(features[i], features[i + 1], num_groups))
        
        # Upsampling path
        self.ups = nn.ModuleList()
        for i in range(len(features) - 1, 0, -1):
            self.ups.append(Up(features[i], features[i - 1], num_groups))
        
        # Output convolution (logits, no activation)
        self.outc = nn.Conv2d(features[0], out_channels, kernel_size=1)
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: Input tensor [B, C_in, H, W]
        
        Returns:
            Output logits [B, C_out, H, W]
        """
        # Encoder path with skip connections
        skips = []
        x = self.inc(x)
        skips.append(x)
        
        for down in self.downs:
            x = down(x)
            skips.append(x)
        
        # Remove last skip (bottleneck)
        skips = skips[:-1]
        
        # Decoder path
        for i, up in enumerate(self.ups):
            x = up(x, skips[-(i + 1)])
        
        # Output
        logits = self.outc(x)
        
        return logits


def create_unet(config: dict) -> UNet:
    """
    Create U-Net model from config.
    
    Args:
        config: Configuration dict with model parameters
    
    Returns:
        UNet model instance
    """
    model_cfg = config.get('model', {})
    
    return UNet(
        in_channels=model_cfg.get('in_channels', 2),
        out_channels=model_cfg.get('out_channels', 1),
        features=model_cfg.get('features', [32, 64, 128, 256]),
        num_groups=model_cfg.get('num_groups', 8),
    )


if __name__ == '__main__':
    # Test model
    model = UNet(in_channels=2, out_channels=1, features=[32, 64, 128, 256])
    x = torch.randn(2, 2, 256, 256)
    y = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
