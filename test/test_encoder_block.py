import sys, os 
sys.path.insert(0, os.getcwd())
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from models import EncoderBlock as MyEncoderBlock

torch.manual_seed(0)

from utils import copy_weights_from_torch, make_causal_mask

# def copy_weights_from_torch(torch_layer: nn.TransformerEncoderLayer, my_layer: MyEncoderBlock):
#     """
#     Copy weights from torch TransformerEncoderLayer into custom block.
#     Assumes same config:
#     - same d_model
#     - same nhead
#     - same dim_feedforward
#     - same bias setting
#     - activation='relu'
#     - norm_first=False
#     """

#     # ---- MultiheadAttention ----
#     # torch self_attn uses one big in_proj_weight of shape (3D, D)
#     D = my_layer.mha.d_model

#     with torch.no_grad():
#         # Split q, k, v from torch in_proj_weight
#         Wq, Wk, Wv = torch_layer.self_attn.in_proj_weight.chunk(3, dim=0)
#         my_layer.mha.Wq.weight.copy_(Wq)
#         my_layer.mha.Wk.weight.copy_(Wk)
#         my_layer.mha.Wv.weight.copy_(Wv)

#         if my_layer.mha.Wq.bias is not None:
#             bq, bk, bv = torch_layer.self_attn.in_proj_bias.chunk(3, dim=0)
#             my_layer.mha.Wq.bias.copy_(bq)
#             my_layer.mha.Wk.bias.copy_(bk)
#             my_layer.mha.Wv.bias.copy_(bv)

#         my_layer.mha.Wo.weight.copy_(torch_layer.self_attn.out_proj.weight)
#         if my_layer.mha.Wo.bias is not None:
#             my_layer.mha.Wo.bias.copy_(torch_layer.self_attn.out_proj.bias)

#         # ---- FFN ----
#         my_layer.ffn[0].weight.copy_(torch_layer.linear1.weight)
#         my_layer.ffn[2].weight.copy_(torch_layer.linear2.weight)
#         my_layer.ffn[0].bias.copy_(torch_layer.linear1.bias)
#         my_layer.ffn[2].bias.copy_(torch_layer.linear2.bias)

#         # ---- LayerNorm ----
#         my_layer.ln1.gamma.copy_(torch_layer.norm1.weight)
#         my_layer.ln1.beta.copy_(torch_layer.norm1.bias)
#         my_layer.ln2.gamma.copy_(torch_layer.norm2.weight)
#         my_layer.ln2.beta.copy_(torch_layer.norm2.bias)


# def make_causal_mask(B, T, device):
#     """
#     Returns mask broadcastable to (B, h, T, T)
#     1 = keep, 0 = mask out
#     """
#     base = torch.tril(torch.ones(T, T, device=device))
#     return base.view(1, 1, T, T).expand(B, 1, T, T)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ---- Config ----
    B = 2
    T = 5
    D = 16
    H = 4
    D_FF = 32
    EPS = 1e-5
    USE_BIAS = True

    x = torch.randn(B, T, D, device=device)

    # Optional mask
    mask = None
    # mask = make_causal_mask(B, T, device)

    # ---- Torch reference layer ----
    torch_layer = nn.TransformerEncoderLayer(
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

    # ---- Your custom layer ----
    my_layer = MyEncoderBlock(
        d_model=D,
        nhead=H,
        dim_feedforward=D_FF,
        eps=EPS,
        bias=USE_BIAS,
    ).to(device)

    # ---- Copy weights so both models are identical ----
    copy_weights_from_torch(torch_layer, my_layer)

    # ---- Forward pass ----
    torch_layer.eval()
    my_layer.eval()

    with torch.no_grad():
        # For torch layer:
        # src_mask shape should be (T, T), with True meaning "blocked"
        if mask is None:
            y_torch = torch_layer(x)
        else:
            # convert our keep-mask to torch's bool block-mask
            src_mask = ~(mask[0, 0].bool())  # shape (T, T)
            y_torch = torch_layer(x, src_mask=src_mask)

        y_mine, attn = my_layer(x, mask=mask)

    # ---- Compare ----
    max_abs_diff = (y_torch - y_mine).abs().max().item()
    mean_abs_diff = (y_torch - y_mine).abs().mean().item()
    allclose = torch.allclose(y_torch, y_mine, atol=1e-6, rtol=1e-5)

    print("Torch output shape :", y_torch.shape)
    print("My output shape    :", y_mine.shape)
    print("Attention shape    :", attn.shape if attn is not None else None)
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