import torch
from torch import nn
from torch.nn import functional as F
from decoder import VAE_AttentionBlock, VAE_ResidualBlock

class VAE_Encoder(nn.Sequential):
    def __init__(self, ):
        super().__init__(
                
            # (Batch_size, 3, H, W) -> (Batch_size, 128, H, W)
            nn.Conv2d(3, 128, kernel_size=3, padding=1),
            # (Batch_size, 128, H/2, W/2) -> (Batch_size, 128, H/2, W/2)
            VAE_ResidualBlock(128, 128),
            # (Batch_size, 128, H/2, W/2) -> (Batch_size, 128, H/2, W/2)
            VAE_ResidualBlock(128, 128),

            # (Batch_size, 128, H, W) -> (Batch_size, 128, H/2, W/2)
            nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=0),
            # (Batch_size, 128, H/2, W/2) -> (Batch_size, 256, H/2, W/2)
            VAE_ResidualBlock(128, 256),
            # (Batch_size, 256, H/2, W/2) -> (Batch_size, 256, H/2, W/2)
            VAE_ResidualBlock(256, 256),

            # (Batch_size, 256, H/2, W/2) -> (Batch_size, 256, H/4, W/4)
            nn.Conv2d(256, 256, kernel_size=3, stride=2, padding=0),
            # (Batch_size, 128, H/4, W/4) -> (Batch_size, 128, H/4, W/4)
            VAE_ResidualBlock(256, 512),
            # (Batch_size, 128, H/4, W/4) -> (Batch_size, 128, H/4, W/4)
            VAE_ResidualBlock(512, 512),

            # (Batch_size, 512, H/4, W/4) -> (Batch_size, 512, H/8, W/8)
            nn.Conv2d(512, 512, kernel_size=3, stride=2, padding=0),
            # (Batch_size, 512, H/8, W/8) -> (Batch_size, 512, H/8, W/8)
            VAE_ResidualBlock(512, 512),
            # (Batch_size, 512, H/8, W/8) -> (Batch_size, 512, H/8, W/8)
            VAE_ResidualBlock(512, 512),

            # (Batch_size, 512, H/8, W/8) -> (Batch_size, 512, H/8, W/8)
            VAE_ResidualBlock(512, 512),
            # (Batch_size, 512, H/8, W/8) -> (Batch_size, 512, H/8, W/8)
            VAE_AttentionBlock(512),
            # (Batch_size, 512, H/8, W/8) -> (Batch_size, 512, H/8, W/8)
            VAE_ResidualBlock(512, 512),

            # (Batch_size, 512, H/8, W/8) -> (Batch_size, 512, H/8, W/8)
            nn.GroupNorm(32, 512),
            # (Batch_size, 512, H/8, W/8) -> (Batch_size, 512, H/8, W/8)
            nn.SiLU(),

            # (Batch_size, 512, H/8, W/8) -> (Batch_size, 8, H/8, W/8)
            nn.Conv2d(512, 8, kernel_size=3, padding=1),
            # (Batch_size, 8, H/8, W/8) -> (Batch_size, 8, H/8, W/8)
            nn.Conv2d(8, 8, kernel_size=3, padding=1),

        )
    
    def forward(self, x: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        # x: (Bs, C, H, W)
        # noise: (B, Out_C, H/8, W/8)

        for module in self:
            if getattr(module, 'stride', None) == (2,2):
                # (Padding L, R, T, B)
                x= F.pad(x, (0,1,0,1))
            x = module(x)

        # (B, 8, H/8, W/8) -> two tensors of shape (B, 4, H/8, W/8)
        mean, logvar = torch.chunk(x, 2, dim=1)

        # (B, 4, H/8, W/8) -> (B, 4, H/8, W/8)
        logvar = torch.clamp(logvar, -30, 20)
        variance = torch.exp(logvar)
        stdev = torch.sqrt(variance)

        # Z = N(0,1)
        # X = N(mean, variance) = mean + stdev * Z
        x = mean + stdev * noise
        x *= 0.18215

        return x
