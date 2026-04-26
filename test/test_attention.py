import sys, os 
sys.path.insert(0, os.getcwd())
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from models import Attention

torch.manual_seed(0)



def main():
    # Example shape:
    # B = batch size
    # h = number of heads
    # Tq = query length
    # Tk = key/value length
    # d = head dimension
    B, h, Tq, Tk, d = 2, 3, 4, 5, 8

    Q = torch.randn(B, h, Tq, d)
    K = torch.randn(B, h, Tk, d)
    V = torch.randn(B, h, Tk, d)

    # Optional mask shape broadcastable to (B, h, Tq, Tk)
    # Here we make a random 0/1 mask
    mask = torch.randint(0, 2, (B, 1, Tq, Tk), dtype=torch.bool)

    my_attn = Attention()

    # -----------------------------
    # Your implementation
    # -----------------------------
    out_my, attn_my = my_attn(Q, K, V, mask=mask)

    # -----------------------------
    # PyTorch equivalent
    # -----------------------------
    # scaled_dot_product_attention expects:
    # - attn_mask where True means "take part in attention"
    #   for boolean masks
    out_torch = F.scaled_dot_product_attention(
        Q, K, V,
        attn_mask=mask,
        dropout_p=0.0,
        is_causal=False
    )

    # -----------------------------
    # Manual reference for attn
    # -----------------------------
    scores_ref = (Q @ K.transpose(-2, -1)) / math.sqrt(d)
    scores_ref = scores_ref.masked_fill(mask == 0, float("-inf"))
    attn_ref = F.softmax(scores_ref, dim=-1)
    out_ref = attn_ref @ V

    # -----------------------------
    # Compare
    # -----------------------------
    print("max |out_my - out_torch| =", (out_my - out_torch).abs().max().item())
    print("allclose(out_my, out_torch) =", torch.allclose(out_my, out_torch, atol=1e-6))

    print("max |attn_my - attn_ref| =", (attn_my - attn_ref).abs().max().item())
    print("allclose(attn_my, attn_ref) =", torch.allclose(attn_my, attn_ref, atol=1e-6))

    print("max |out_my - out_ref| =", (out_my - out_ref).abs().max().item())
    print("allclose(out_my, out_ref) =", torch.allclose(out_my, out_ref, atol=1e-6))


if __name__ == "__main__":
    main()