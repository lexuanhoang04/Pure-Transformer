"""Minimal training loop for the Transformer model on random toy data."""
import torch
from torch import nn, optim

from models.model.transformer import Transformer


def make_batch(batch_size, seq_len, d_model, vocab_size, device):
    """Random src/tgt embeddings and target token ids for a toy batch.

    Returns:
        src: (B, seq_len, D)
        tgt: (B, seq_len, D)
        labels: (B, seq_len) int64 target token ids
    """
    src = torch.randn(batch_size, seq_len, d_model, device=device)
    tgt = torch.randn(batch_size, seq_len, d_model, device=device)
    labels = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    return src, tgt, labels


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    d_model = 64
    nhead = 8
    eps = 1e-5
    dim_feedforward = 256
    bias = True
    num_layers = 2
    vocab_size = 1000

    batch_size = 8
    seq_len = 16
    num_steps = 100
    lr = 3e-4

    model = Transformer(
        d_model, nhead, eps, dim_feedforward, bias, num_layers, vocab_size
    ).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for step in range(1, num_steps + 1):
        src, tgt, labels = make_batch(batch_size, seq_len, d_model, vocab_size, device)

        logits = model(src, tgt, src_mask=None, tgt_mask=None)  # (B, seq_len, vocab_size)
        loss = criterion(logits.reshape(-1, vocab_size), labels.reshape(-1))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % 10 == 0:
            print(f"step {step:4d} | loss {loss.item():.4f}")


if __name__ == "__main__":
    main()
