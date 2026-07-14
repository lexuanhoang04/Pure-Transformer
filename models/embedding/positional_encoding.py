"""Positional encoding module."""
import torch
from torch import nn


class PositionalEncoding(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, T, D = x.shape

        assert D % 2 == 0, f"Dimension must be even"

        # create row index array for i shape (T, 1)
        device = x.device
        dtype = x.dtype

        i = torch.arange(T, device=device, dtype=dtype).unsqueeze(1)
        j = torch.arange(D, device=device, dtype=dtype).unsqueeze(0)
        PE = torch.zeros((T, D), device=device, dtype=dtype)

        # building the inside of sin/cos: i * 1/10000**(j/d)
        inside = i * 1/(10000**(2*(j//2)/D)) # (T, D)

        # create the output
        PE = torch.zeros((T,D))

        # index map
        PE[:,0::2] = torch.sin(inside[:,0::2])
        PE[:,1::2] = torch.cos(inside[:,1::2])

        return x + PE # automatically broadcast to (B, T, D)
