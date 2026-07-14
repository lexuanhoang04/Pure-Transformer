# Pure Transformer

A from-scratch PyTorch implementation of Transformer building blocks for learning purposes.

## Layout

```
models/       # package: layers, blocks, embedding, encoder/decoder, transformer
test/         # unit tests for each module
utils_master/ # shared utilities (submodule)
train.py      # training entry point
thoughts.txt  # design notes
```

## Modules

- `models.layers.LayerNorm(dims, eps)` — normalizes over the last dim with learnable `gamma`, `beta`.
- `models.embedding.PositionalEncoding` — sinusoidal positional encoding added to input of shape `(B, T, D)`.
- `models.layers.MultiHeadAttention(d_model, nhead, bias)` — vectorized attention operating on `(B, h, T, dh)`.
- `models.blocks.EncoderBlock` / `DecoderBlock` — MHA + FFN with residual + LayerNorm.
- `models.model.Encoder` / `Decoder` / `Transformer` — full encoder-decoder stack.

Tensor shape conventions used throughout: `B` batch, `T` target length, `S` source length, `D` model dim, `h` heads, `dh = D / h`.

## Running tests

```bash
python -m pytest test/
```

## Training

```bash
python train.py
```
