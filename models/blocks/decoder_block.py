"""Decoder block: masked MHA + cross-MHA + FFN with residual connections and layer norm."""
from torch import nn
from models.layers import MultiHeadAttention, LayerNorm


class DecoderBlock(nn.Module):
    def __init__(self, d_model, nhead, eps, dim_feedforward, bias):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead

        self.mha_mask = MultiHeadAttention(d_model, nhead, bias)
        self.mha = MultiHeadAttention(d_model, nhead, bias)

        self.ln1 = LayerNorm(d_model, eps)
        self.ln2 = LayerNorm(d_model, eps)
        self.ln3 = LayerNorm(d_model, eps)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward, bias),
            nn.ReLU(),
            nn.Linear(dim_feedforward, d_model, bias)
        )

    def forward(self, src_enc, tgt, tgt_mask):
        a, attn = self.mha_mask(tgt, tgt, tgt, tgt_mask)

        a_ln1 = self.ln1(a + tgt)

        a2, attn2 = self.mha(a_ln1, src_enc, src_enc)
        a_ln2 = self.ln2(a2 + a_ln1)

        f = self.ffn(a_ln2)

        x2 = self.ln3(a_ln2 + f)

        return x2, attn2
