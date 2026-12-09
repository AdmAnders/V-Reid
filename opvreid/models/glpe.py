"""Global-Local Multi-Part Embedding (GLPE), Sec. 3.2, Eqs. (18)-(21).

Branches: global (P = 1), two horizontal stripes (P = 2), three horizontal stripes (P = 3)
-> 6 pooled vectors v^(p), 6 classifiers l^(p) = W^(p) v^(p), 6 unit-norm embeddings e^(p).
Inference descriptor: E = mean_p e^(p) (Eq. 21), re-normalised for Euclidean retrieval.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class GeM(nn.Module):
    def __init__(self, p=3.0, eps=1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x):
        return x.clamp(min=self.eps).pow(self.p).mean(dim=(-2, -1)).pow(1.0 / self.p)


def _stripes(H, n):
    """Row ranges of n horizontal stripes covering all H rows (the last one takes the remainder)."""
    step = H // n
    return [(i * step, (i + 1) * step if i < n - 1 else H) for i in range(n)]


class GLPE(nn.Module):
    def __init__(self, dim, num_classes, parts=(1, 2, 3), pooling="avg", descriptor="mean", bnneck=False):
        super().__init__()
        self.parts = tuple(parts)
        self.n = sum(self.parts)
        self.pool = GeM() if pooling == "gem" else None
        self.descriptor = descriptor
        self.bnneck = nn.ModuleList([nn.BatchNorm1d(dim) for _ in range(self.n)]) if bnneck else None
        if self.bnneck is not None:
            for bn in self.bnneck:
                bn.bias.requires_grad_(False)
        self.classifiers = nn.ModuleList([nn.Linear(dim, num_classes, bias=False) for _ in range(self.n)])
        for c in self.classifiers:
            nn.init.normal_(c.weight, std=0.001)

    def _pool(self, x):
        return self.pool(x) if self.pool is not None else x.mean(dim=(-2, -1))

    def pooled(self, x):
        H = x.shape[2]
        vs = []
        for n in self.parts:
            for a, b in _stripes(H, n):
                vs.append(self._pool(x[:, :, a:b, :]).float())
        return vs                                                     # 6 x (B, C)

    def forward(self, x):
        vs = self.pooled(x)
        embs = [F.normalize(v, dim=1) for v in vs]
        if not self.training:
            if self.descriptor == "concat":
                return F.normalize(torch.cat(embs, dim=1), dim=1)
            return F.normalize(torch.stack(embs, 1).mean(1), dim=1)    # Eq. 21
        cls_in = [bn(v) for bn, v in zip(self.bnneck, vs)] if self.bnneck is not None else vs
        logits = [c(v) for c, v in zip(self.classifiers, cls_in)]
        return logits, embs
