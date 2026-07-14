"""Test Decoder against nn.TransformerDecoder."""
import sys, os
sys.path.insert(0, os.getcwd())
import torch
import torch.nn as nn

from models import Decoder as MyDecoder
from utils import copy_decoder_weights_from_torch, make_causal_mask

torch.manual_seed(42)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ---- Config ----
    B          = 2
    T          = 5    # target sequence length
    S          = 7    # source sequence length
    D          = 64
    H          = 4
    D_FF       = 256
    EPS        = 1e-5
    USE_BIAS   = True
    NUM_LAYERS = 4

    tgt     = torch.randn(B, T, D, device=device)
    src_enc = torch.randn(B, S, D, device=device)

    # causal mask over tgt: 0=keep, -inf=blocked
    tgt_mask       = make_causal_mask(B, T, device)  # (B, 1, T, T)
    torch_tgt_mask = tgt_mask[0, 0]                  # (T, T) for torch

    # ---- Torch reference ----
    torch_decoder_layer = nn.TransformerDecoderLayer(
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

    torch_decoder = nn.TransformerDecoder(
        decoder_layer=torch_decoder_layer,
        num_layers=NUM_LAYERS,
    )

    # ---- Our decoder ----
    our_decoder = MyDecoder(
        d_model=D,
        nhead=H,
        eps=EPS,
        dim_feedforward=D_FF,
        bias=USE_BIAS,
        num_layers=NUM_LAYERS,
    ).to(device)

    # ---- Copy weights layer by layer ----
    for i in range(NUM_LAYERS):
        copy_decoder_weights_from_torch(torch_decoder.layers[i], our_decoder.layers[i])

    # ---- Forward pass ----
    torch_decoder.eval()
    our_decoder.eval()

    with torch.no_grad():
        # torch: forward(tgt, memory, tgt_mask=...)
        y_torch = torch_decoder(tgt, src_enc, tgt_mask=torch_tgt_mask)

        # ours: forward(src_enc, tgt, tgt_mask)
        y_mine = our_decoder(src_enc, tgt, tgt_mask)

    # ---- Compare ----
    max_abs_diff  = (y_torch - y_mine).abs().max().item()
    mean_abs_diff = (y_torch - y_mine).abs().mean().item()
    allclose = torch.allclose(y_torch, y_mine, atol=1e-6, rtol=1e-5)

    print("Torch output shape :", y_torch.shape)
    print("Our output shape   :", y_mine.shape)
    print(f"Max abs diff       : {max_abs_diff:.10f}")
    print(f"Mean abs diff      : {mean_abs_diff:.10f}")
    print("Allclose?          :", allclose)

    if not allclose:
        print("\nFirst few values from torch:")
        print(y_torch[0, 0, :5])
        print("\nFirst few values from ours:")
        print(y_mine[0, 0, :5])


if __name__ == "__main__":
    main()
