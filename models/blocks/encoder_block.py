"""Encoder block: MHA + FFN with residual connections and layer norm."""
from torch import nn
from models.layers import MultiHeadAttention, LayerNorm


class EncoderBlock(nn.Module):
    def __init__(self, d_model, nhead, eps, dim_feedforward, bias):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead

        self.mha = MultiHeadAttention(d_model, nhead, bias)
        self.ln1 = LayerNorm(d_model, eps)
        self.ln2 = LayerNorm(d_model, eps)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward, bias),
            nn.ReLU(),
            nn.Linear(dim_feedforward, d_model, bias)
        )

    def forward(self, src, mask=None):
        a, attn = self.mha(src, src, src, attn_mask=mask)
        x1 = self.ln1(src + a)

        f = self.ffn(x1)
        x2 = self.ln2(x1 + f)

        return x2, attn
