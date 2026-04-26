import torch
import torch.nn.functional as F
import sys, os 
sys.path.insert(0, os.getcwd())
from models import LayerNorm   # your implementation


def test_layernorm(dims=(8, 16), device="cpu"):
    torch.manual_seed(0)

    x = torch.randn(*dims, device=device, requires_grad=True)
    eps = 1e-5

    normalized_shape = x.shape[1:]
    weight = torch.randn(*normalized_shape, device=device)
    bias = torch.randn(*normalized_shape, device=device)

    # PyTorch reference
    y_ref = F.layer_norm(x, normalized_shape, weight, bias, eps)

    # Your LayerNorm
    ln = LayerNorm(dims=dims, eps=eps).to(device)

    # Copy params (adjust names if needed)
    ln.gamma.data.copy_(weight)
    ln.beta.data.copy_(bias)

    y = ln(x)

    # ---------- Forward check ----------
    max_abs = (y - y_ref).abs().max().item()
    print("max abs error:", max_abs)

    assert torch.allclose(y, y_ref, atol=1e-5), "Forward mismatch!"

    # ---------- Backward check ----------
    loss_ref = y_ref.sum()
    loss = y.sum()

    loss_ref.backward(retain_graph=True)
    grad_ref = x.grad.clone()

    x.grad.zero_()
    loss.backward()
    grad = x.grad

    max_grad_err = (grad - grad_ref).abs().max().item()
    print("max grad error:", max_grad_err)

    assert torch.allclose(grad, grad_ref, atol=1e-5), "Backward mismatch!"

    print("✅ Passed!")


if __name__ == "__main__":
    test_layernorm((32, 128), "cpu")

    if torch.cuda.is_available():
        test_layernorm((32, 128), "cuda")
