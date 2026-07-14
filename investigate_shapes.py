"""
Script to investigate tensor shapes at each step of the transformer.

Runs a forward pass with print statements after every sub-operation:
positional encoding, Q/K/V projections, attention scores, attention weights,
per-head output, MHA output, residual + layer norm, FFN layers, etc.

Uses MultiHeadAttentionLoop (the working MHA) from models.py.
EncoderBlock is re-implemented inline here to avoid bugs in the current models.py.
No decoder exists yet, so only the encoder stack is covered.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from models import LayerNorm, PositionalEncoding, MultiHeadAttentionLoop

# ── Config ────────────────────────────────────────────────────────────────────
B             = 2    # batch size
T             = 6    # sequence length (tokens)
D             = 16   # d_model (must be even and divisible by nhead)
NHEAD         = 4    # number of attention heads
DIM_FF        = 32   # feedforward hidden dim
NUM_BLOCKS    = 2    # number of encoder blocks
EPS           = 1e-5
BIAS          = True

SEP = "─" * 60


def shape(name, tensor):
    print(f"  {name:40s} {tuple(tensor.shape)}")


# ── Instrumented MHA forward ───────────────────────────────────────────────────

def mha_forward_verbose(mha: MultiHeadAttentionLoop, query, key, value,
                        block_idx, mha_label,
                        attn_mask=None, key_pad_mask=None):
    """Run MultiHeadAttentionLoop forward step-by-step, printing shapes."""
    print(f"\n  [{mha_label}] Multi-Head Attention  (block {block_idx})")
    shape("input query", query)
    shape("input key",   key)
    shape("input value", value)

    Q = mha.Wq(query)
    K = mha.Wk(key)
    V = mha.Wv(value)
    shape("Q after Wq projection", Q)
    shape("K after Wk projection", K)
    shape("V after Wv projection", V)

    B, T, D_ = Q.shape
    B, S, _  = K.shape
    dh = D_ // mha.nhead

    Q_h = Q.reshape(B, T, mha.nhead, dh)
    K_h = K.reshape(B, S, mha.nhead, dh)
    V_h = V.reshape(B, S, mha.nhead, dh)
    shape("Q split into heads (B,T,h,dh)", Q_h)
    shape("K split into heads (B,S,h,dh)", K_h)
    shape("V split into heads (B,S,h,dh)", V_h)

    attn_outputs = []
    attn_weights_list = []

    for i in range(mha.nhead):
        Q_i = Q_h[:, :, i, :]
        K_i = K_h[:, :, i, :]
        V_i = V_h[:, :, i, :]

        scores_i = torch.bmm(Q_i, K_i.transpose(1, 2)) / math.sqrt(dh)
        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                scores_i.masked_fill_(attn_mask, float("-inf"))
            else:
                scores_i += attn_mask
        if key_pad_mask is not None:
            kpm = key_pad_mask.unsqueeze(1).expand(B, T, S)
            if kpm.dtype == torch.bool:
                scores_i.masked_fill_(kpm, float("-inf"))
            else:
                scores_i += kpm

        w_i = F.softmax(scores_i, dim=-1)
        out_i = torch.bmm(w_i, V_i)

        if i == 0:
            shape(f"  head 0 scores (B,T,S)", scores_i)
            shape(f"  head 0 attn weights (B,T,S)", w_i)
            shape(f"  head 0 output (B,T,dh)", out_i)

        attn_outputs.append(out_i)
        attn_weights_list.append(w_i.unsqueeze(1))

    concat = torch.cat(attn_outputs, dim=-1)
    attn_weights = torch.cat(attn_weights_list, dim=1)
    shape("concatenated heads (B,T,D)", concat)
    shape("all attn weights (B,h,T,S)", attn_weights)

    out = mha.Wo(concat)
    shape("MHA output after Wo (B,T,D)", out)

    return out, attn_weights


# ── Instrumented Encoder Block ─────────────────────────────────────────────────

def encoder_block_forward_verbose(mha, ln1, ln2, ffn_linear1, ffn_relu,
                                  ffn_linear2, src, block_idx,
                                  attn_mask=None, key_pad_mask=None):
    """Run one encoder block step-by-step, printing shapes at each sub-step."""
    print(f"\n{SEP}")
    print(f"ENCODER BLOCK {block_idx}")
    print(SEP)
    shape("block input (B,T,D)", src)

    # Self-attention (Q=K=V=src for encoder)
    attn_out, attn_weights = mha_forward_verbose(
        mha, src, src, src, block_idx, "self-attn",
        attn_mask=attn_mask, key_pad_mask=key_pad_mask
    )

    # Add & Norm 1
    print(f"\n  [Add & Norm 1]")
    residual1 = src + attn_out
    shape("after residual (src + attn_out)", residual1)
    x1 = ln1(residual1)
    shape("after LayerNorm 1 (B,T,D)", x1)

    # FFN
    print(f"\n  [Feed-Forward Network]")
    shape("FFN input (B,T,D)", x1)
    ff1 = ffn_linear1(x1)
    shape("after Linear 1 (B,T,dim_ff)", ff1)
    ff2 = ffn_relu(ff1)
    shape("after ReLU (B,T,dim_ff)", ff2)
    ff3 = ffn_linear2(ff2)
    shape("after Linear 2 (B,T,D)", ff3)

    # Add & Norm 2
    print(f"\n  [Add & Norm 2]")
    residual2 = x1 + ff3
    shape("after residual (x1 + ffn_out)", residual2)
    x2 = ln2(residual2)
    shape("after LayerNorm 2 (B,T,D)", x2)

    print(f"\n  block {block_idx} output (B,T,D): {tuple(x2.shape)}")
    return x2, attn_weights


# ── Build model components ─────────────────────────────────────────────────────

pe = PositionalEncoding()

blocks = []
for _ in range(NUM_BLOCKS):
    blocks.append({
        "mha":  MultiHeadAttentionLoop(D, NHEAD, BIAS),
        "ln1":  LayerNorm(D, EPS),
        "ln2":  LayerNorm(D, EPS),
        "ff1":  nn.Linear(D, DIM_FF, bias=BIAS),
        "relu": nn.ReLU(),
        "ff2":  nn.Linear(DIM_FF, D, bias=BIAS),
    })

# ── Dummy input ────────────────────────────────────────────────────────────────

print(f"\n{'═'*60}")
print("TRANSFORMER SHAPE INVESTIGATION")
print(f"  B={B}, T={T}, D={D}, nhead={NHEAD}, dim_ff={DIM_FF}, "
      f"num_blocks={NUM_BLOCKS}")
print(f"{'═'*60}")

x = torch.randn(B, T, D)
print(f"\n{SEP}")
print("INPUT")
print(SEP)
shape("raw token embeddings (B,T,D)", x)

x = pe(x)
shape("after PositionalEncoding (B,T,D)", x)

print(f"\n{SEP}")
print("ENCODER INPUT")
print(SEP)
shape("encoder input (B,T,D)", x)
encoder_input = x.clone()

# ── Encoder stack ──────────────────────────────────────────────────────────────

for idx, blk in enumerate(blocks):
    x, _ = encoder_block_forward_verbose(
        mha=blk["mha"],
        ln1=blk["ln1"],
        ln2=blk["ln2"],
        ffn_linear1=blk["ff1"],
        ffn_relu=blk["relu"],
        ffn_linear2=blk["ff2"],
        src=x,
        block_idx=idx,
    )

print(f"\n{'═'*60}")
print("ENCODER OUTPUT")
print('═'*60)
shape("encoder output (B,T,D)", x)

# ── Decoder note ───────────────────────────────────────────────────────────────
print(f"\n{'═'*60}")
print("DECODER")
print('═'*60)
print("  No decoder implemented yet in models.py.")
print("  Decoder would add:")
print("    masked self-attn → Add&Norm → cross-attn → Add&Norm → FFN → Add&Norm")
print(f"{'═'*60}\n")
