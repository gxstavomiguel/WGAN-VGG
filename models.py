"""
Arquitetura WGAN-VGG para denoising de TC de baixa dose.
Baseado em: SSinyu/WGAN-VGG (https://github.com/SSinyu/WGAN-VGG)
Paper: Yang et al., IEEE TMI 2018. DOI: 10.1109/TMI.2018.2827462
"""
import torch
import torch.nn as nn
from torchvision import models


# ─── Generator (8 camadas conv, igual ao paper) ───────────────────────────────
class Generator(nn.Module):
    def __init__(self, channels=1, features=32):
        super(Generator, self).__init__()
        layers = []
        layers += [nn.Conv2d(channels, features, kernel_size=3, padding=1), nn.ReLU(inplace=True)]
        for _ in range(6):
            layers += [
                nn.Conv2d(features, features, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(features),
                nn.ReLU(inplace=True)
            ]
        layers += [nn.Conv2d(features, channels, kernel_size=3, padding=1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ─── Discriminator (6 camadas conv + 2 FC) ────────────────────────────────────
class Discriminator(nn.Module):
    def __init__(self, channels=1, patch_size=64):
        super(Discriminator, self).__init__()

        def conv_block(in_c, out_c, stride):
            return [
                nn.Conv2d(in_c, out_c, kernel_size=3, stride=stride, padding=1, bias=False),
                nn.BatchNorm2d(out_c),
                nn.LeakyReLU(0.2, inplace=True)
            ]

        layers = []
        layers += [nn.Conv2d(channels, 64, kernel_size=3, stride=1, padding=1), nn.LeakyReLU(0.2, inplace=True)]
        layers += conv_block(64,  64,  stride=2)
        layers += conv_block(64,  128, stride=1)
        layers += conv_block(128, 128, stride=2)
        layers += conv_block(128, 256, stride=1)
        layers += conv_block(256, 256, stride=2)
        self.features = nn.Sequential(*layers)

        dummy = torch.zeros(1, channels, patch_size, patch_size)
        feat_size = self.features(dummy).view(1, -1).shape[1]

        self.classifier = nn.Sequential(
            nn.Linear(feat_size, 1024),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(1024, 1)
        )

    def forward(self, x):
        feat = self.features(x).view(x.size(0), -1)
        return self.classifier(feat)


# ─── VGG para perceptual loss ─────────────────────────────────────────────────
class VGGFeatureExtractor(nn.Module):
    def __init__(self):
        super(VGGFeatureExtractor, self).__init__()
        vgg = models.vgg19(weights=models.VGG19_Weights.DEFAULT)
        self.features = nn.Sequential(*list(vgg.features.children())[:18])
        for param in self.parameters():
            param.requires_grad = False

    def forward(self, x):
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        return self.features(x)