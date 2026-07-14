"""Layer normalization module."""
import torch
from torch import nn


class LayerNorm(nn.Module):
    def __init__(self, dims, eps):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(dims))
        self.beta = nn.Parameter(torch.zeros(dims))

    def forward(self, x):
        mean_x = torch.mean(x, dim=-1, keepdim=True)
        var_x = torch.var(x, dim=-1, keepdim=True, unbiased = False)

        y = (x - mean_x) / torch.sqrt(var_x + self.eps) * self.gamma + self.beta
        return y
