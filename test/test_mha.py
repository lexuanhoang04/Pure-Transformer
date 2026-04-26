import sys, os 
sys.path.insert(0, os.getcwd())
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

#from models import Attention 
from models import MultiHeadAttention as MyMultiHeadAttention 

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
    
    # create query key value
    query = torch.randn(size=(B, T, D))
    key = torch.randn(size=(B, S, D))
    value = torch.randn(size=(B, S, D))
    
    # get our output
    my_out, my_attn = my_mha(query=query, key=key, value=value)

    # get their output
    torch_out, torch_attn = torch_mha(query=query, key=key, value=value, average_attn_weights=False)
    
    # assert 
    assert torch.allclose(my_out, torch_out, atol=1e-6), "Output mismatch"
    assert torch.allclose(my_attn, torch_attn, atol=1e-6), "Attention weights mismatch"
    print("All tests passed!")

if __name__ == "__main__":
    main()