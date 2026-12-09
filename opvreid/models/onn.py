"""Operational neuron layer (Eq. 7 of the paper).

Instead of a linear map W x, every output is a Q-th order Taylor-type polynomial of the input,

    o = f( sum_{q=0..Q} W^(q) x^q ),        f = tanh,

with one learned weight matrix per power (the q = 0 term is the bias). Gradients follow
Eqs. (9)-(10) automatically through autograd.

The powers are computed in fp32 even under autocast, and the higher-order weights start small
(scaled by ``high_order_init``), as recommended in Sec. 5 of the paper for stable training.
"""
import math

import torch
import torch.nn as nn


class ONNLinear(nn.Module):
    def __init__(self, in_features, out_features, order=3, bias=True, activation="tanh",
                 high_order_init=0.1):
        super().__init__()
        if order < 1:
            raise ValueError("order must be >= 1")
        self.in_features, self.out_features, self.order = in_features, out_features, order
        self.weight = nn.Parameter(torch.empty(order, in_features, out_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        self.activation = nn.Tanh() if activation == "tanh" else nn.Identity()
        bound = math.sqrt(6.0 / (in_features + out_features))          # Xavier-uniform
        with torch.no_grad():
            for q in range(order):
                self.weight[q].uniform_(-bound, bound).mul_(high_order_init ** q)

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            powers = torch.cat([x ** (q + 1) for q in range(self.order)], dim=-1)   # (..., Q*in)
            out = powers @ self.weight.reshape(self.order * self.in_features, self.out_features)
            if self.bias is not None:
                out = out + self.bias
            return self.activation(out)

    def extra_repr(self):
        return f"in={self.in_features}, out={self.out_features}, order={self.order}"
