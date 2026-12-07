import torch
import torch.nn as nn


class TwoLayerNet(nn.Module):
    """f(x) = a^T sigma(W x) / scale, with optional biases off by default."""

    def __init__(self, d_in: int, width: int, d_out: int = 1,
                 activation: str = "relu", bias: bool = False):
        super().__init__()
        self.W = nn.Linear(d_in, width, bias=bias)
        self.a = nn.Linear(width, d_out, bias=bias)
        self.act = {"relu": torch.relu, "tanh": torch.tanh,
                    "linear": lambda z: z}[activation]

    def forward(self, x):
        return self.a(self.act(self.W(x)))
