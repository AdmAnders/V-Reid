"""Losses of Eq. (2): label-smoothing cross-entropy and triplet loss, summed over the GLPE branches."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossEntropyLabelSmooth(nn.Module):
    def __init__(self, epsilon=0.1):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, logits, targets):
        logp = F.log_softmax(logits.float(), dim=1)
        n = logits.shape[1]
        smooth = torch.full_like(logp, self.epsilon / n)
        smooth.scatter_(1, targets.unsqueeze(1), 1 - self.epsilon + self.epsilon / n)
        return (-smooth * logp).sum(1).mean()


def _pairwise(x):
    d = (x.unsqueeze(1) - x.unsqueeze(0)).pow(2).sum(-1)
    return d.clamp(min=1e-12).sqrt()


class TripletLoss(nn.Module):
    """mining="hard": batch-hard (hardest positive / negative per anchor);
    mining="all": batch-all (mean over all violating triplets)."""

    def __init__(self, margin=0.3, mining="hard"):
        super().__init__()
        self.margin, self.mining = margin, mining

    def forward(self, emb, labels):
        d = _pairwise(emb.float())
        same = labels.unsqueeze(0) == labels.unsqueeze(1)
        eye = torch.eye(len(labels), dtype=torch.bool, device=emb.device)
        pos, neg = same & ~eye, ~same
        if self.mining == "hard":
            ap = (d * pos).max(1).values
            an = d.masked_fill(~neg, float("inf")).min(1).values
            valid = pos.any(1) & neg.any(1)
            if not valid.any():
                return emb.sum() * 0
            return F.relu(ap - an + self.margin)[valid].mean()
        t = d.unsqueeze(2) - d.unsqueeze(1) + self.margin            # (a, p, n)
        mask = pos.unsqueeze(2) & neg.unsqueeze(1)
        t = F.relu(t) * mask
        n_active = (t > 1e-16).sum()
        return t.sum() / n_active.clamp(min=1)


class ReIDLoss(nn.Module):
    """L = sum_b [ lambda_ce * CE(l_b) + lambda_tri * Tri(e_b) ]   (Eq. 2)"""

    def __init__(self, cfg):
        super().__init__()
        self.ce = CrossEntropyLabelSmooth(cfg["label_smoothing"])
        self.tri = TripletLoss(cfg["triplet_margin"], cfg["triplet_mining"])
        self.l_ce, self.l_tri = cfg["lambda_ce"], cfg["lambda_tri"]

    def forward(self, logits, embs, labels):
        ce = sum(self.ce(l, labels) for l in logits)
        tri = sum(self.tri(e, labels) for e in embs)
        return self.l_ce * ce + self.l_tri * tri, {"ce": ce.detach(), "tri": tri.detach()}
