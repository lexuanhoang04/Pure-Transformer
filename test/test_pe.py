import math
import torch
import sys, os
sys.path.insert(0, os.getcwd())
from models import PositionalEncoding  # your implementation


# ---------------------------------------------------------------------------
# PyTorch official reference PE (from pytorch.org/tutorials/beginner/
# transformer_tutorial.html), adapted to (B, T, D) batch-first layout.
# dropout=0 so outputs are deterministic.
# ---------------------------------------------------------------------------
def reference_pe(x: torch.Tensor) -> torch.Tensor:
    """Pure-function reference: returns x + PE using the official formula."""
    B, T, D = x.shape
    position = torch.arange(T, device=x.device).unsqueeze(1).float()          # (T,1)
    div_term = torch.exp(
        torch.arange(0, D, 2, device=x.device).float() * (-math.log(10000.0) / D)
    )                                                                            # (D/2,)
    pe = torch.zeros(T, D, device=x.device)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return x + pe   # broadcast over batch


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_input(B, T, D, device, seed=42):
    torch.manual_seed(seed)
    return torch.randn(B, T, D, device=device)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_output_shape(device="cpu"):
    """Output shape must equal input shape."""
    pe = PositionalEncoding().to(device)
    x = _make_input(4, 10, 16, device)
    y = pe(x)
    assert y.shape == x.shape, f"Shape mismatch: got {y.shape}, expected {x.shape}"
    print("test_output_shape passed")


def test_forward_values(B=2, T=20, D=16, device="cpu"):
    """PE output must match the official PyTorch reference formula."""
    pe = PositionalEncoding().to(device)
    x = _make_input(B, T, D, device)

    y     = pe(x)
    y_ref = reference_pe(x)

    max_err = (y - y_ref).abs().max().item()
    print(f"test_forward_values  max abs error: {max_err:.2e}")
    assert torch.allclose(y, y_ref, atol=1e-5), \
        f"Forward value mismatch! max abs error = {max_err}"
    print("test_forward_values passed")


def test_pe_matrix_values(T=20, D=16, device="cpu"):
    """The PE matrix itself (i.e. y - x) must match the reference PE matrix."""
    pe = PositionalEncoding().to(device)
    x = torch.zeros(1, T, D, device=device)   # zero input -> output IS the PE matrix

    y     = pe(x)
    y_ref = reference_pe(x)

    max_err = (y - y_ref).abs().max().item()
    print(f"test_pe_matrix_values  max abs error: {max_err:.2e}")
    assert torch.allclose(y, y_ref, atol=1e-5), \
        f"PE matrix mismatch! max abs error = {max_err}"
    print("test_pe_matrix_values passed")


def test_batch_invariance(T=15, D=8, device="cpu"):
    """PE must be identical across all items in the batch."""
    pe = PositionalEncoding().to(device)
    torch.manual_seed(0)
    x = torch.randn(4, T, D, device=device)
    y = pe(x)

    # PE added to each batch item is the same, so (y - x) must be identical rows
    pe_added = y - x   # (4, T, D)
    for b in range(1, 4):
        max_err = (pe_added[0] - pe_added[b]).abs().max().item()
        assert max_err < 1e-6, \
            f"PE differs between batch items 0 and {b}: max diff = {max_err}"
    print("test_batch_invariance passed")


def test_different_shapes(device="cpu"):
    """Run forward-value check for several (B, T, D) shapes."""
    pe = PositionalEncoding().to(device)
    shapes = [
        (1,  1,  2),
        (1, 50, 64),
        (8, 30, 128),
        (16, 100, 512),
    ]
    for B, T, D in shapes:
        x     = _make_input(B, T, D, device)
        y     = pe(x)
        y_ref = reference_pe(x)
        max_err = (y - y_ref).abs().max().item()
        assert torch.allclose(y, y_ref, atol=1e-5), \
            f"Mismatch for shape ({B},{T},{D}): max abs error = {max_err:.2e}"
        print(f"  shape ({B:3d},{T:4d},{D:4d})  max abs error: {max_err:.2e}  OK")
    print("test_different_shapes passed")


def test_input_unchanged(device="cpu"):
    """PE should not modify the original input tensor (it must add, not in-place)."""
    pe = PositionalEncoding().to(device)
    x = _make_input(2, 10, 8, device)
    x_clone = x.clone()
    _ = pe(x)
    assert torch.equal(x, x_clone), "Input tensor was modified in-place!"
    print("test_input_unchanged passed")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    for device in (["cpu"] + (["cuda"] if torch.cuda.is_available() else [])):
        print(f"\n=== device: {device} ===")
        test_output_shape(device)
        test_forward_values(device=device)
        test_pe_matrix_values(device=device)
        test_batch_invariance(device=device)
        test_different_shapes(device=device)
        test_input_unchanged(device=device)
    print("\n✅ All tests passed!")
