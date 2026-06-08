"""
model.py  --  Stage 4: BUILD the model.
========================================
Convolutional autoencoder for 224x224 colour images:

  (3,224,224) --[ResNet18 encoder]--> (512,7,7) latent --[decoder]--> (3,224,224)

Encoder = pretrained ResNet18 with its classifier head removed (reuses
ImageNet feature-extraction instead of learning it from scratch).
Decoder = custom ConvTranspose2d stack that doubles the size each step
(7->14->28->56->112->224), ending in Sigmoid so pixels land in 0..1.

Run `python model.py` for a shape self-test.
"""

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet18_Weights


class Encoder(nn.Module):
    """ResNet18 up to the last conv block -> (512, 7, 7) feature map."""

    def __init__(self, pretrained=True):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = models.resnet18(weights=weights)
        # drop the final avgpool + fc (those are for classification)
        self.features = nn.Sequential(*list(backbone.children())[:-2])

    def forward(self, x):
        return self.features(x)


class Decoder(nn.Module):
    """(512,7,7) -> (3,224,224), doubling spatial size each block."""

    def __init__(self):
        super().__init__()

        def up(in_ch, out_ch):
            # kernel=4, stride=2, padding=1 exactly doubles H and W
            return nn.Sequential(
                nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            )

        self.decode = nn.Sequential(
            up(512, 256),   # 7  -> 14
            up(256, 128),   # 14 -> 28
            up(128, 64),    # 28 -> 56
            up(64, 32),     # 56 -> 112
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),  # 112 -> 224
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.decode(x)


class ConvAutoencoder(nn.Module):
    def __init__(self, pretrained_encoder=True):
        super().__init__()
        self.encoder = Encoder(pretrained=pretrained_encoder)
        self.decoder = Decoder()

    def forward(self, x):
        return self.decoder(self.encoder(x))


if __name__ == "__main__":
    model = ConvAutoencoder(pretrained_encoder=False)   # skip download for shape test
    dummy = torch.randn(2, 3, 224, 224)
    out = model(dummy)
    latent = model.encoder(dummy)
    print(f"Input        : {tuple(dummy.shape)}")
    print(f"Latent       : {tuple(latent.shape)}")
    print(f"Reconstruction: {tuple(out.shape)}")
    print(f"Parameters   : {sum(p.numel() for p in model.parameters()):,}")
    assert out.shape == dummy.shape
    print("OK: shapes match.")
