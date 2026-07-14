"""Decoder: stack of DecoderBlocks."""
from torch import nn
from models.blocks import DecoderBlock


class Decoder(nn.Module):
    def __init__(self, d_model, nhead, eps, dim_feedforward, bias, num_layers):
        super().__init__()
        self.layers = nn.ModuleList([DecoderBlock(
            d_model,
            nhead,
            eps,
            dim_feedforward,
            bias
        ) for _ in range(num_layers)])

    def forward(self, src_enc, tgt, tgt_mask):
        """
        src_enc: shape (B, src_len, D) — encoder output
        tgt: shape (B, tgt_len, D)
        tgt_mask: shape (B, 1, tgt_len, tgt_len) — causal mask over tgt

        return x: shape (B, tgt_len, D)
        """
        x = tgt
        for layer in self.layers:
            x, _ = layer(src_enc, x, tgt_mask)

        return x
