"""Networks for the GAN refiner (scripts/train_refiner.py): U-Net generator and PatchGAN discriminator."""
import torch
import torch.nn as nn
import torch.nn.functional as F

def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.InstanceNorm2d(o), nn.LeakyReLU(0.2, True),
                         nn.Conv2d(o, o, 3, padding=1), nn.InstanceNorm2d(o), nn.LeakyReLU(0.2, True))


class UNet(nn.Module):
    def __init__(self, cin=3, cout=2, w=32):
        super().__init__()
        self.d = nn.ModuleList([block(cin, w), block(w, 2 * w), block(2 * w, 4 * w), block(4 * w, 8 * w)])
        self.u = nn.ModuleList([block(12 * w, 4 * w), block(6 * w, 2 * w), block(3 * w, w)])
        self.out = nn.Conv2d(w, cout, 1)

    def forward(self, x):
        skips = []
        for i, b in enumerate(self.d):
            x = b(x if i == 0 else F.avg_pool2d(x, 2))
            skips.append(x)
        for b, s in zip(self.u, reversed(skips[:-1])):
            x = b(torch.cat([F.interpolate(x, size=s.shape[-2:], mode="bilinear", align_corners=False), s], 1))
        return torch.sigmoid(self.out(x))


class PatchD(nn.Module):
    def __init__(self, cin=5, w=64):
        super().__init__()
        layers, c = [], cin
        for k, o in enumerate([w, 2 * w, 4 * w]):
            layers += [nn.Conv2d(c, o, 4, stride=2, padding=1)] + ([nn.InstanceNorm2d(o)] if k else []) + [nn.LeakyReLU(0.2, True)]
            c = o
        layers += [nn.Conv2d(c, 1, 4, padding=1)]
        self.net = nn.Sequential(*layers)

    def forward(self, inp, img):
        return self.net(torch.cat([inp, img], 1))
