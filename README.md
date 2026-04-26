# Pure Transformer

A from-scratch PyTorch implementation of Transformer building blocks for learning purposes.

## Layout

```
models.py    # core modules: LayerNorm, PositionalEncoding, MultiHeadAttention, EncoderBlock, MyGPT2
test/        # unit tests for each module
toy/         # standalone toy scripts (e.g., positional embedding)
plot/        # plots produced by toy scripts
lessons.txt  # notes collected while implementing
thoughts.txt # design notes
```

## Modules

- `LayerNorm(dims, eps)` — normalizes over the last dim with learnable `gamma`, `beta`.
- `PositionalEncoding()` — sinusoidal positional encoding added to input of shape `(B, T, D)`.
- `MultiHeadAttentionLoop(d_model, nhead, bias)` — for-loop reference implementation.
- `MultiHeadAttention(d_model, nhead, bias)` — vectorized version operating on `(B, h, T, dh)`.
- `EncoderBlock(d_model, nhead, eps, dim_feedforward, bias)` — MHA + FFN with residual + LayerNorm.
- `MyGPT2(d_model, h, eps, block_number)` — stack of encoder blocks.

Tensor shape conventions used throughout: `B` batch, `T` target length, `S` source length, `D` model dim, `h` heads, `dh = D / h`.

## Running tests

```bash
python -m pytest test/
```
