import sys, os 
sys.path.insert(0, os.getcwd())
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

#from models import Attention 
from models import MultiHeadAttentionLoop as MyMultiHeadAttention 

from torch.nn import MultiheadAttention
torch.manual_seed(0)


def make_causal_mask(T, device):
    # lower triangular mask: (T, T)
    mask = torch.tril(torch.ones(T, T, device=device))
    return mask


def main():
    device = "cpu"

    # ----------------------------
    # config
    # ----------------------------
    B = 2
    T = 5
    S = 4
    D = 16
    h = 4
    bias = False 

    # initialize our instance of mha
    my_mha = MyMultiHeadAttention(d_model=D, nhead=h, bias=bias)

    # initialize Torch MHA
    torch_mha = MultiheadAttention(embed_dim=D, num_heads=h, batch_first=True, bias=bias) 

    # copy the weights from my_mha to torch_mha
    with torch.no_grad():
        # qkv merged projection
        torch_mha.in_proj_weight[:D].copy_(my_mha.Wq.weight)
        torch_mha.in_proj_weight[D:2*D].copy_(my_mha.Wk.weight)
        torch_mha.in_proj_weight[2*D:3*D].copy_(my_mha.Wv.weight)

        if my_mha.Wq.bias is not None:
            torch_mha.in_proj_bias[:D].copy_(my_mha.Wq.bias)
            torch_mha.in_proj_bias[D:2*D].copy_(my_mha.Wk.bias)
            torch_mha.in_proj_bias[2*D:3*D].copy_(my_mha.Wv.bias)

        # output projection
        torch_mha.out_proj.weight.copy_(my_mha.Wo.weight)
        if my_mha.Wo.bias is not None:
            torch_mha.out_proj.bias.copy_(my_mha.Wo.bias)
    
    # create Q K V
    Q = torch.randn(size=(B, T, D))
    K = torch.randn(size=(B, S, D))
    V = torch.randn(size=(B, S, D))
    
    # get our output
    out, attn = my_mha(Q, K, V)
if __name__ == "__main__":
    main()