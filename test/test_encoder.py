import sys, os
sys.path.insert(0, os.getcwd())
import torch
from torch import nn

from models import Encoder as MyEncoder
from utils import make_causal_mask, copy_weights_from_torch
# Fix seed for reproducibility
torch.manual_seed(42)

# Hyperparameters
batch_size = 2
seq_len = 5
d_model = 64
nhead = 4
dim_feedforward = 256
num_layers = 12
# Inputs: (Sequence Length, Batch Size, Feature Dimension)
# Note: PyTorch's default is batch_first=False, though batch_first=True is common. 
# Match whatever your custom implementation uses!
src = torch.randn(batch_size, seq_len, d_model)


# Baseline module
torch_encoder_layer = nn.TransformerEncoderLayer(
    d_model=d_model, 
    nhead=nhead, 
    dim_feedforward=dim_feedforward,
    dropout=0.0, # CRITICAL: Set dropout to 0 for deterministic testing
    batch_first=True
)


torch_encoder = nn.TransformerEncoder(
    encoder_layer=torch_encoder_layer,
    num_layers=num_layers,
    mask_check=False 
)

our_encoder = MyEncoder(
    d_model=d_model,
    nhead=nhead,
    eps = 1e-05,
    dim_feedforward=dim_feedforward,
    bias=True,
    num_layers=num_layers
)

# copy the weights 

for i in range(num_layers):
    torch_encoder_layer = torch_encoder.layers[i]
    our_encoder_layer = our_encoder.layers[i]
    copy_weights_from_torch(torch_encoder_layer, our_encoder_layer)
    torch_encoder.layers[i] = torch_encoder_layer 
    our_encoder.layers[i] = our_encoder_layer

device = src.device

# create mask: shape (batch_size, 1, seq_len, seq_len), 0=keep -inf=blocked
causal_mask = make_causal_mask(batch_size, seq_len, device)

# torch encoder expects (T, T) float additive mask with same convention
torch_mask = causal_mask[0, 0]  # (seq_len, seq_len)

# run the models
torch_encoder.eval()
our_encoder.eval()

with torch.no_grad():
    torch_out = torch_encoder(src, mask=torch_mask)
    our_out = our_encoder(src, causal_mask)

# compare the results
max_abs_diff  = (torch_out - our_out).abs().max().item()
mean_abs_diff = (torch_out - our_out).abs().mean().item()
allclose = torch.allclose(torch_out, our_out, atol=1e-6, rtol=1e-5)

print("Torch output shape :", torch_out.shape)
print("Our output shape   :", our_out.shape)
print(f"Max abs diff       : {max_abs_diff:.10f}")
print(f"Mean abs diff      : {mean_abs_diff:.10f}")
print("Allclose?          :", allclose)

if not allclose:
    print("\nFirst few values from torch:")
    print(torch_out[0, 0, :5])
    print("\nFirst few values from ours:")
    print(our_out[0, 0, :5])