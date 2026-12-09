"""Full model: backbone -> OT-GFAM -> GLPE (Fig. 1)."""
import torch.nn as nn

from .backbone import Backbone
from .gfam import OTGFAM
from .glpe import GLPE


class OpVReID(nn.Module):
    def __init__(self, num_classes, cfg):
        super().__init__()
        self.backbone = Backbone(cfg["backbone"], cfg.get("pretrained", True), cfg["last_stride"])
        dim = self.backbone.out_channels
        self.reduce = nn.Identity()
        if cfg.get("gfam_dim") and cfg["gfam_dim"] != dim:          # optional 1x1 projection (e.g. ResNet-50: 2048 -> 1024)
            self.reduce = nn.Sequential(nn.Conv2d(dim, cfg["gfam_dim"], 1, bias=False), nn.BatchNorm2d(cfg["gfam_dim"]))
            dim = cfg["gfam_dim"]
        self.use_gfam = cfg.get("use_gfam", True)
        self.ot_gfam = OTGFAM(dim, window_size=cfg["window_size"], depth=cfg["gfam_depth"],
                              head_dim=cfg["head_dim"], onn_order=cfg["onn_order"],
                              mlp_ratio=cfg["mlp_ratio"], residual=cfg["gfam_residual"],
                              drop_path=cfg["drop_path"], high_order_init=cfg["onn_high_order_init"],
                              gate_reduction=cfg["gate_reduction"]) if self.use_gfam else nn.Identity()
        self.use_glpe = cfg.get("use_glpe", True)
        parts = (1, 2, 3) if self.use_glpe else (1,)                  # baseline: global branch only
        self.glpe = GLPE(dim, num_classes, parts=parts, pooling=cfg["pooling"], descriptor=cfg["descriptor"],
                         bnneck=cfg["bnneck"])
        self.feat_dim = dim

    def forward(self, x):
        return self.glpe(self.ot_gfam(self.reduce(self.backbone(x))))
