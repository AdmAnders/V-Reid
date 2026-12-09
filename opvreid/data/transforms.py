"""Augmentation of Algorithm 1: resize, flip, colour jitter, random erasing (+ pad/crop)."""
import math
import random

import torch
from torchvision import transforms as T

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]                # ImageNet statistics


class RandomErasing:
    def __init__(self, p=0.5, sl=0.02, sh=0.4, r1=0.3):
        self.p, self.sl, self.sh, self.r1 = p, sl, sh, r1

    def __call__(self, img):
        if random.random() >= self.p:
            return img
        _, h, w = img.shape
        for _ in range(100):
            area = random.uniform(self.sl, self.sh) * h * w
            ar = random.uniform(self.r1, 1 / self.r1)
            eh, ew = int(round(math.sqrt(area * ar))), int(round(math.sqrt(area / ar)))
            if ew < w and eh < h:
                y, x = random.randint(0, h - eh), random.randint(0, w - ew)
                img[:, y:y + eh, x:x + ew] = torch.tensor(MEAN).view(3, 1, 1)
                return img
        return img


def build_transforms(cfg):
    size = tuple(cfg["img_size"]) if isinstance(cfg["img_size"], (list, tuple)) else (cfg["img_size"],) * 2
    bicubic = T.InterpolationMode.BICUBIC
    train = [T.Resize(size, interpolation=bicubic)]
    if cfg["pad"]:
        train += [T.Pad(cfg["pad"]), T.RandomCrop(size)]
    train += [T.RandomHorizontalFlip(0.5)]
    if cfg["color_jitter"]:
        cj = cfg["color_jitter"]
        train += [T.ColorJitter(cj, cj, cj, 0)]
    train += [T.ToTensor(), T.Normalize(MEAN, STD)]
    if cfg["random_erasing"]:
        train += [RandomErasing(cfg["random_erasing"])]
    test = T.Compose([T.Resize(size, interpolation=bicubic), T.ToTensor(), T.Normalize(MEAN, STD)])
    return T.Compose(train), test
