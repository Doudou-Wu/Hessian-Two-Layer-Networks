import torch
from hessian2l import TwoLayerNet, full_hessian, hessian_vector_product

torch.manual_seed(0)


def _setup():
    model = TwoLayerNet(d_in=3, width=4, activation="tanh").double()
    x = torch.randn(16, 3, dtype=torch.float64)
    y = torch.randn(16, 1, dtype=torch.float64)
    return model, torch.nn.functional.mse_loss, x, y


def test_hessian_symmetric_and_matches_hvp():
    model, loss_fn, x, y = _setup()
    H = full_hessian(model, loss_fn, x, y)
    assert torch.allclose(H, H.T, atol=1e-10)
    v = torch.randn(H.shape[0], dtype=torch.float64)
    hv = hessian_vector_product(model, loss_fn, x, y, v)
    assert torch.allclose(H @ v, hv, atol=1e-8)
