"""Encoder: stack of EncoderBlocks."""
from torch import nn
from models.blocks import EncoderBlock
from models.embedding import PositionalEncoding


class Encoder(nn.Module):
    def __init__(self, d_model, nhead, eps, dim_feedforward, bias, num_layers):
        super().__init__()
        self.layers = nn.ModuleList([EncoderBlock(
            d_model,
            nhead,
            eps,
            dim_feedforward,
            bias
        ) for _ in range(num_layers)])

        self.pos_enc = PositionalEncoding()

    def forward(self, src, src_mask):
        """
        src: shape (B, seq_len, D)
        src_mask: shape (B, 1, seq_len, seq_len)
        """
        x = src
        for layer in self.layers:
            x, _ = layer(x, src_mask)

        return x
