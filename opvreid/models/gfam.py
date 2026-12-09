"""Operational Transformer with Global Fusion Attention Module (OT-GFAM), Sec. 3.1.

One OT-GFAM block = W-GFAM sub-block followed by SW-GFAM sub-block (Eqs. 3-4):

    N = LN(F);   Z = [F +] GFAM(N) + MLP(N);   F' = LN(Z)

GFAM (Figs. 3-4, Eqs. 5-6, 12-17):
    A = sigmoid(MLP(GAP(F)))                    channel gate from the un-normalised input
    X_w = partition(roll(N, -M//2) if shifted)  non-overlapping M x M windows
    D, K, V = ONN_q(X_w * A), ONN_k(X_w * A), ONN_v(X_w * A)
    out = roll_back(fold(softmax(D K^T / sqrt(d_k)) V))

The shifted variant uses the usual cyclic-shift attention mask so that tokens that only became
neighbours through the roll do not attend to each other.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .onn import ONNLinear


def window_partition(x, ws):
    """(B, H, W, C) -> (B * nW, ws*ws, C)"""
    B, H, W, C = x.shape
    x = x.view(B, H // ws, ws, W // ws, ws, C).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(-1, ws * ws, C)


def window_reverse(w, ws, B, H, W):
    """(B * nW, ws*ws, C) -> (B, H, W, C)"""
    C = w.shape[-1]
    x = w.view(B, H // ws, W // ws, ws, ws, C).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(B, H, W, C)


def shifted_window_mask(H, W, ws, shift, device):
    """(nW, ws*ws, ws*ws) additive mask (0 / -inf) for the cyclically shifted windows."""
    img = torch.zeros(1, H, W, 1, device=device)
    cnt = 0
    for hs in (slice(0, -ws), slice(-ws, -shift), slice(-shift, None)):
        for wsl in (slice(0, -ws), slice(-ws, -shift), slice(-shift, None)):
            img[:, hs, wsl, :] = cnt
            cnt += 1
    win = window_partition(img, ws).squeeze(-1)                       # (nW, ws*ws)
    mask = win.unsqueeze(1) - win.unsqueeze(2)
    return mask.masked_fill(mask != 0, float("-inf")).masked_fill(mask == 0, 0.0)


class GFAM(nn.Module):
    """Window attention whose D/K/V projections are operational (ONN) layers."""

    def __init__(self, dim, window_size=7, shift=0, head_dim=128, onn_order=3, gate_reduction=4,
                 high_order_init=0.1, attn_drop=0.0):
        super().__init__()
        self.dim, self.ws, self.shift = dim, window_size, shift
        self.heads = max(1, dim // head_dim)
        self.scale = (dim // self.heads) ** -0.5
        self.gate = nn.Sequential(nn.Linear(dim, dim // gate_reduction), nn.GELU(),
                                  nn.Linear(dim // gate_reduction, dim), nn.Sigmoid())
        self.onn_q = ONNLinear(dim, dim, onn_order, high_order_init=high_order_init)
        self.onn_k = ONNLinear(dim, dim, onn_order, high_order_init=high_order_init)
        self.onn_v = ONNLinear(dim, dim, onn_order, high_order_init=high_order_init)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = attn_drop

    def forward(self, normed, raw):
        """normed: LN(F) as (B, H, W, C); raw: F as (B, C, H, W) for the gate (Eq. 6)."""
        B, H, W, C = normed.shape
        gate = self.gate(raw.mean(dim=(2, 3)))                                    # (B, C)
        ws = self.ws
        pad_h, pad_w = (-H) % ws, (-W) % ws
        x = F.pad(normed, (0, 0, 0, pad_w, 0, pad_h)) if pad_h or pad_w else normed
        Hp, Wp = H + pad_h, W + pad_w
        shift = self.shift if min(Hp, Wp) > ws else 0        # one window only: shifting is a no-op
        if shift:
            x = torch.roll(x, shifts=(-shift, -shift), dims=(1, 2))               # Eq. 14
        win = window_partition(x, ws)                                             # (B*nW, N, C)
        nW = win.shape[0] // B
        win = win * gate.repeat_interleave(nW, dim=0).unsqueeze(1).to(win.dtype)  # X_w ⊙ A

        def heads(t):
            return t.view(t.shape[0], t.shape[1], self.heads, C // self.heads).transpose(1, 2)
        q, k, v = heads(self.onn_q(win)), heads(self.onn_k(win)), heads(self.onn_v(win))
        mask = None
        if shift or pad_h or pad_w:
            m = torch.zeros(nW, ws * ws, ws * ws, device=win.device)
            if shift:
                m = m + shifted_window_mask(Hp, Wp, ws, shift, win.device)        # (nW, N, N)
            if pad_h or pad_w:                                                    # padded tokens are never keys
                pad = torch.zeros(1, Hp, Wp, 1, device=win.device)
                pad[:, H:, :, :] = 1
                pad[:, :, W:, :] = 1
                if shift:
                    pad = torch.roll(pad, shifts=(-shift, -shift), dims=(1, 2))
                pw = window_partition(pad, ws).squeeze(-1)                         # (nW, N)
                m = m.masked_fill(pw[:, None, :] > 0, float("-inf"))
            idx = torch.arange(ws * ws, device=win.device)
            m[:, idx, idx] = 0.0                    # every token can attend itself: no all -inf row
            mask = m.unsqueeze(1).repeat(B, 1, 1, 1)                              # (B*nW, 1, N, N)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                             dropout_p=self.attn_drop if self.training else 0.0)
        out = self.proj(out.transpose(1, 2).reshape(win.shape[0], -1, C).to(self.proj.weight.dtype))
        out = window_reverse(out, ws, B, Hp, Wp)
        if shift:
            out = torch.roll(out, shifts=(shift, shift), dims=(1, 2))              # Eq. 17
        return out[:, :H, :W, :]


class GFAMSubBlock(nn.Module):
    """LN -> (GFAM || MLP) -> add -> LN   (Eq. 3 for W-GFAM, Eq. 4 for SW-GFAM)."""

    def __init__(self, dim, shift, mlp_ratio=4.0, residual=True, drop_path=0.0, **gfam_kw):
        super().__init__()
        self.norm_in = nn.LayerNorm(dim)
        self.gfam = GFAM(dim, shift=shift, **gfam_kw)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        self.norm_out = nn.LayerNorm(dim)
        self.residual = residual
        self.drop_path = drop_path

    def _dp(self, x):
        if not self.training or self.drop_path == 0:
            return x
        keep = torch.rand(x.shape[0], 1, 1, 1, device=x.device) >= self.drop_path
        return x * keep / (1 - self.drop_path)

    def forward(self, x):                                   # x: (B, C, H, W)
        t = x.permute(0, 2, 3, 1)
        n = self.norm_in(t)
        z = self._dp(self.gfam(n, x)) + self._dp(self.mlp(n))
        if self.residual:
            z = z + t
        return self.norm_out(z).permute(0, 3, 1, 2).contiguous()


class OTGFAM(nn.Module):
    """W-GFAM followed by SW-GFAM (Fig. 2)."""

    def __init__(self, dim, window_size=7, depth=1, **kw):
        super().__init__()
        blocks = []
        for _ in range(depth):
            blocks += [GFAMSubBlock(dim, shift=0, window_size=window_size, **kw),
                       GFAMSubBlock(dim, shift=window_size // 2, window_size=window_size, **kw)]
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x):
        return self.blocks(x)
