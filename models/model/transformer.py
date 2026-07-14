"""Full Transformer and GPT2-style models."""
from torch import nn
from models.blocks import EncoderBlock
from models.model.encoder import Encoder
from models.model.decoder import Decoder


class MyGPT2(nn.Module):
    def __init__(self, d_model, h, eps, block_number):
        super().__init__()
        self.blocks = nn.ModuleList([
            EncoderBlock(d_model, h, eps) for _ in range(block_number)
        ])

    def forward(self, X, mask=None):
        for block in self.blocks:
            X, attn = block(X, mask)

        return X


class Transformer(nn.Module):
    def __init__(self, d_model, nhead, eps, dim_feedforward, bias, num_layers, vocab_size):
        super().__init__()
        self.encoder = Encoder(d_model, nhead, eps, dim_feedforward, bias, num_layers)
        self.decoder = Decoder(d_model, nhead, eps, dim_feedforward, bias, num_layers)
        self.linear = nn.Linear(d_model, vocab_size)

    def forward(self, src, tgt, src_mask, tgt_mask):
        """
        src: (B, src_len, D)
        tgt: (B, tgt_len, D)
        returns logits: (B, tgt_len, vocab_size)
        """
        src_enc = self.encoder(src, src_mask)          # (B, src_len, D)
        tgt_out = self.decoder(src_enc, tgt, tgt_mask) # (B, tgt_len, D)
        logits  = self.linear(tgt_out)                 # (B, tgt_len, vocab_size)
        return logits
