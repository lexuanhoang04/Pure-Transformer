"""Test DecoderBlock against nn.TransformerDecoderLayer."""
import sys, os
sys.path.insert(0, os.getcwd())
import torch
import torch.nn as nn

from models import DecoderBlock as MyDecoderBlock
from utils import copy_decoder_weights_from_torch, make_causal_mask

torch.manual_seed(0)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ---- Config ----
    B = 2
    T = 5   # target sequence length
    S = 7   # source sequence length
    D = 16
    H = 4
    D_FF = 32
    EPS = 1e-5
    USE_BIAS = True

    # tgt: decoder input, shape (B, T, D)
    # src_enc: encoder output, shape (B, S, D)
    tgt = torch.randn(B, T, D, device=device)
    src_enc = torch.randn(B, S, D, device=device)

    # causal mask over tgt: shape (1, 1, T, T), 0=keep -inf=blocked
    tgt_mask = make_causal_mask(B, T, device)  # (B, 1, T, T)
    torch_tgt_mask = tgt_mask[0, 0]            # (T, T) for torch

    # ---- Torch reference layer ----
    torch_layer = nn.TransformerDecoderLayer(
        d_model=D,
        nhead=H,
        dim_feedforward=D_FF,
        dropout=0.0,
        activation="relu",
        layer_norm_eps=EPS,
        batch_first=True,
        norm_first=False,
        bias=USE_BIAS,
    ).to(device)

    # ---- Custom layer ----
    my_layer = MyDecoderBlock(
        d_model=D,
        nhead=H,
        eps=EPS,
        dim_feedforward=D_FF,
        bias=USE_BIAS,
    ).to(device)

    # ---- Copy weights ----
    copy_decoder_weights_from_torch(torch_layer, my_layer)

    # ---- Forward pass ----
    torch_layer.eval()
    my_layer.eval()

    with torch.no_grad():
        # torch: forward(tgt, memory, tgt_mask=...)
        y_torch = torch_layer(tgt, src_enc, tgt_mask=torch_tgt_mask)

        # ours: forward(src_enc, tgt, tgt_mask)
        y_mine, attn = my_layer(src_enc, tgt, tgt_mask)

    # ---- Compare ----
    max_abs_diff  = (y_torch - y_mine).abs().max().item()
    mean_abs_diff = (y_torch - y_mine).abs().mean().item()
    allclose = torch.allclose(y_torch, y_mine, atol=1e-6, rtol=1e-5)

    print("Torch output shape :", y_torch.shape)
    print("My output shape    :", y_mine.shape)
    print("Attn shape         :", attn.shape if attn is not None else None)
    print(f"Max abs diff       : {max_abs_diff:.10f}")
    print(f"Mean abs diff      : {mean_abs_diff:.10f}")
    print("Allclose?          :", allclose)

    if not allclose:
        print("\nFirst few values from torch:")
        print(y_torch[0, 0, :5])
        print("\nFirst few values from mine:")
        print(y_mine[0, 0, :5])


if __name__ == "__main__":
    main()
