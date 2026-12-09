"""Backbones with the last down-sampling removed ("last stride = 1").

At 224 x 224 input the final feature map is 14 x 14 instead of 7 x 7, which is what the paper's
part sizes assume (h2 = H / 2 = 7, Sec. 3.2) and gives OT-GFAM 2 x 2 windows of 7 x 7, so the
shifted-window stage actually connects neighbouring windows.
"""
import timm
import torch.nn as nn


class Backbone(nn.Module):
    def __init__(self, name="convnext_large.fb_in22k", pretrained=True, last_stride=1):
        super().__init__()
        self.net = timm.create_model(name, pretrained=pretrained, num_classes=0, global_pool="")
        arch = name.split(".")[0]
        if last_stride == 1:
            if arch.startswith("convnext"):
                ds = self.net.stages[-1].downsample          # Sequential(LayerNorm2d, Conv2d k2 s2)
                conv = ds[-1]
                conv.stride = (1, 1)
                # k=2, s=1 would give H-1; pad one row/column so H stays the same (14 x 14 at 224)
                ds.insert(len(ds) - 1, nn.ZeroPad2d((0, 1, 0, 1)))
            elif arch.startswith("resnet"):
                blk = self.net.layer4[0]
                blk.conv2.stride = (1, 1)
                if blk.downsample is not None:
                    for i, m in enumerate(blk.downsample):
                        if isinstance(m, nn.Conv2d):
                            m.stride = (1, 1)
                        elif isinstance(m, nn.AvgPool2d):               # resnet*d variants
                            blk.downsample[i] = nn.Identity()
            else:
                raise ValueError(f"last_stride=1 is implemented for convnext* and resnet*, not {arch}")
        self.out_channels = self.net.num_features

    def forward(self, x):
        return self.net.forward_features(x)                  # (B, C, H, W)
