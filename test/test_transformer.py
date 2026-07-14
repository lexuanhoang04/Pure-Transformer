"""Test Transformer against nn.Transformer (encoder+decoder) + a linear layer."""
import sys, os
sys.path.insert(0, os.getcwd())
import torch
import torch.nn as nn

from models import Transformer as MyTransformer
from utils import copy_weights_from_torch, copy_decoder_weights_from_torch, make_causal_mask

torch.manual_seed(42)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ---- Config ----
    B          = 2
    SRC_LEN    = 7
    TGT_LEN    = 5
    D          = 64
    H          = 4
    D_FF       = 256
    EPS        = 1e-5
    USE_BIAS   = True
    NUM_LAYERS = 4
    VOCAB_SIZE = 1000

    src = torch.randn(B, SRC_LEN, D, device=device)
    tgt = torch.randn(B, TGT_LEN, D, device=device)

    # encoder has no mask; decoder needs causal mask over tgt
    tgt_mask       = make_causal_mask(B, TGT_LEN, device)  # (B, 1, T, T)
    torch_tgt_mask = tgt_mask[0, 0]                        # (T, T) for torch

    # ---- Torch reference ----
    torch_transformer = nn.Transformer(
        d_model=D,
        nhead=H,
        num_encoder_layers=NUM_LAYERS,
        num_decoder_layers=NUM_LAYERS,
        dim_feedforward=D_FF,
        dropout=0.0,
        activation="relu",
        layer_norm_eps=EPS,
        batch_first=True,
        bias=USE_BIAS,
    ).to(device)

    # ---- Our transformer ----
    our_transformer = MyTransformer(
        d_model=D,
        nhead=H,
        eps=EPS,
        dim_feedforward=D_FF,
        bias=USE_BIAS,
        num_layers=NUM_LAYERS,
        vocab_size=VOCAB_SIZE,
    ).to(device)

    # ---- Copy weights ----
    for i in range(NUM_LAYERS):
        copy_weights_from_torch(torch_transformer.encoder.layers[i], our_transformer.encoder.layers[i])
        copy_decoder_weights_from_torch(torch_transformer.decoder.layers[i], our_transformer.decoder.layers[i])

    # ---- Forward pass ----
    torch_transformer.eval()
    our_transformer.eval()

    with torch.no_grad():
        # nn.Transformer returns decoder output (B, tgt_len, D), no linear
        torch_dec_out = torch_transformer(src, tgt, tgt_mask=torch_tgt_mask)
        # apply our linear on top to get comparable logits
        torch_logits = our_transformer.linear(torch_dec_out)  # (B, tgt_len, vocab_size)

        # our full forward
        our_logits = our_transformer(src, tgt, None, tgt_mask)  # (B, tgt_len, vocab_size)

    # ---- Compare ----
    max_abs_diff  = (torch_logits - our_logits).abs().max().item()
    mean_abs_diff = (torch_logits - our_logits).abs().mean().item()
    allclose = torch.allclose(torch_logits, our_logits, atol=1e-5, rtol=1e-4)

    print("Torch logits shape :", torch_logits.shape)
    print("Our logits shape   :", our_logits.shape)
    print(f"Max abs diff       : {max_abs_diff:.10f}")
    print(f"Mean abs diff      : {mean_abs_diff:.10f}")
    print("Allclose?          :", allclose)

    if not allclose:
        print("\nFirst few values from torch:")
        print(torch_logits[0, 0, :5])
        print("\nFirst few values from ours:")
        print(our_logits[0, 0, :5])


if __name__ == "__main__":
    main()
