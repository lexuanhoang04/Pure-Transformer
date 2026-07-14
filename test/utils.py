import torch
from torch import nn

from models import EncoderBlock as MyEncoderBlock
from models import DecoderBlock as MyDecoderBlock

def copy_weights_from_torch(torch_layer: nn.TransformerEncoderLayer, my_layer: MyEncoderBlock):
    """
    Copy weights from torch TransformerEncoderLayer into custom block.
    Assumes same config:
    - same d_model
    - same nhead
    - same dim_feedforward
    - same bias setting
    - activation='relu'
    - norm_first=False
    """

    # ---- MultiheadAttention ----
    # torch self_attn uses one big in_proj_weight of shape (3D, D)
    D = my_layer.mha.d_model

    with torch.no_grad():
        # Split q, k, v from torch in_proj_weight
        Wq, Wk, Wv = torch_layer.self_attn.in_proj_weight.chunk(3, dim=0)
        my_layer.mha.Wq.weight.copy_(Wq)
        my_layer.mha.Wk.weight.copy_(Wk)
        my_layer.mha.Wv.weight.copy_(Wv)

        if my_layer.mha.Wq.bias is not None:
            bq, bk, bv = torch_layer.self_attn.in_proj_bias.chunk(3, dim=0)
            my_layer.mha.Wq.bias.copy_(bq)
            my_layer.mha.Wk.bias.copy_(bk)
            my_layer.mha.Wv.bias.copy_(bv)

        my_layer.mha.Wo.weight.copy_(torch_layer.self_attn.out_proj.weight)
        if my_layer.mha.Wo.bias is not None:
            my_layer.mha.Wo.bias.copy_(torch_layer.self_attn.out_proj.bias)

        # ---- FFN ----
        my_layer.ffn[0].weight.copy_(torch_layer.linear1.weight)
        my_layer.ffn[2].weight.copy_(torch_layer.linear2.weight)
        if my_layer.ffn[0].bias is not None:
            my_layer.ffn[0].bias.copy_(torch_layer.linear1.bias)
            my_layer.ffn[2].bias.copy_(torch_layer.linear2.bias)

        # ---- LayerNorm ----
        my_layer.ln1.gamma.copy_(torch_layer.norm1.weight)
        my_layer.ln1.beta.copy_(torch_layer.norm1.bias)
        my_layer.ln2.gamma.copy_(torch_layer.norm2.weight)
        my_layer.ln2.beta.copy_(torch_layer.norm2.bias)


def copy_decoder_weights_from_torch(torch_layer: nn.TransformerDecoderLayer, my_layer: MyDecoderBlock):
    """
    Copy weights from torch TransformerDecoderLayer into custom DecoderBlock.
    Assumes same config: d_model, nhead, dim_feedforward, bias, activation='relu', norm_first=False.

    Mapping:
      torch self_attn       -> my mha_mask  (masked self-attention)
      torch multihead_attn  -> my mha       (cross-attention)
      torch linear1/2       -> my ffn[0/2]
      torch norm1/2/3       -> my ln1/2/3
    """
    with torch.no_grad():
        # ---- Masked self-attention (mha_mask) ----
        Wq, Wk, Wv = torch_layer.self_attn.in_proj_weight.chunk(3, dim=0)
        my_layer.mha_mask.Wq.weight.copy_(Wq)
        my_layer.mha_mask.Wk.weight.copy_(Wk)
        my_layer.mha_mask.Wv.weight.copy_(Wv)
        if my_layer.mha_mask.Wq.bias is not None:
            bq, bk, bv = torch_layer.self_attn.in_proj_bias.chunk(3, dim=0)
            my_layer.mha_mask.Wq.bias.copy_(bq)
            my_layer.mha_mask.Wk.bias.copy_(bk)
            my_layer.mha_mask.Wv.bias.copy_(bv)
        my_layer.mha_mask.Wo.weight.copy_(torch_layer.self_attn.out_proj.weight)
        if my_layer.mha_mask.Wo.bias is not None:
            my_layer.mha_mask.Wo.bias.copy_(torch_layer.self_attn.out_proj.bias)

        # ---- Cross-attention (mha) ----
        Wq, Wk, Wv = torch_layer.multihead_attn.in_proj_weight.chunk(3, dim=0)
        my_layer.mha.Wq.weight.copy_(Wq)
        my_layer.mha.Wk.weight.copy_(Wk)
        my_layer.mha.Wv.weight.copy_(Wv)
        if my_layer.mha.Wq.bias is not None:
            bq, bk, bv = torch_layer.multihead_attn.in_proj_bias.chunk(3, dim=0)
            my_layer.mha.Wq.bias.copy_(bq)
            my_layer.mha.Wk.bias.copy_(bk)
            my_layer.mha.Wv.bias.copy_(bv)
        my_layer.mha.Wo.weight.copy_(torch_layer.multihead_attn.out_proj.weight)
        if my_layer.mha.Wo.bias is not None:
            my_layer.mha.Wo.bias.copy_(torch_layer.multihead_attn.out_proj.bias)

        # ---- FFN ----
        my_layer.ffn[0].weight.copy_(torch_layer.linear1.weight)
        my_layer.ffn[2].weight.copy_(torch_layer.linear2.weight)
        if my_layer.ffn[0].bias is not None:
            my_layer.ffn[0].bias.copy_(torch_layer.linear1.bias)
            my_layer.ffn[2].bias.copy_(torch_layer.linear2.bias)

        # ---- LayerNorm ----
        my_layer.ln1.gamma.copy_(torch_layer.norm1.weight)
        my_layer.ln1.beta.copy_(torch_layer.norm1.bias)
        my_layer.ln2.gamma.copy_(torch_layer.norm2.weight)
        my_layer.ln2.beta.copy_(torch_layer.norm2.bias)
        my_layer.ln3.gamma.copy_(torch_layer.norm3.weight)
        my_layer.ln3.beta.copy_(torch_layer.norm3.bias)


def make_causal_mask(B, T, device):
    """
    Returns additive causal mask broadcastable to (B, h, T, T).
    0 = keep, -inf = blocked (upper triangle).
    """
    base = torch.tril(torch.ones(T, T, device=device))
    base = base.masked_fill(base == 0, float("-inf")).masked_fill(base == 1, 0.0)
    return base.view(1, 1, T, T).expand(B, 1, T, T)
