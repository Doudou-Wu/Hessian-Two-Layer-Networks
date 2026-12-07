"""Hessian utilities. Parameters are treated as one flat vector theta."""
import torch
from torch.func import functional_call, hessian


def _flat_loss_fn(model, loss_fn, x, y):
    names = [n for n, _ in model.named_parameters()]
    shapes = [p.shape for _, p in model.named_parameters()]
    sizes = [p.numel() for _, p in model.named_parameters()]

    def f(theta):
        chunks = torch.split(theta, sizes)
        params = {n: c.view(s) for n, c, s in zip(names, chunks, shapes)}
        return loss_fn(functional_call(model, params, (x,)), y)

    theta0 = torch.cat([p.detach().reshape(-1) for p in model.parameters()])
    return f, theta0


def full_hessian(model, loss_fn, x, y):
    """Exact P x P Hessian (only for small models)."""
    f, theta0 = _flat_loss_fn(model, loss_fn, x, y)
    return hessian(f)(theta0)


def hessian_vector_product(model, loss_fn, x, y, v):
    """H v without forming H (double backprop)."""
    params = [p for p in model.parameters()]
    loss = loss_fn(model(x), y)
    grads = torch.autograd.grad(loss, params, create_graph=True)
    g = torch.cat([gi.reshape(-1) for gi in grads])
    hv = torch.autograd.grad(g @ v, params)
    return torch.cat([h.reshape(-1) for h in hv])


def top_eigenvalues(model, loss_fn, x, y, k=5, iters=100):
    """Top-k eigenvalues (largest |lambda|) by power iteration with deflation (HVP only)."""
    p0 = next(model.parameters())
    P = sum(p.numel() for p in model.parameters())
    eigvals, eigvecs = [], []
    for _ in range(k):
        v = torch.randn(P, dtype=p0.dtype, device=p0.device)
        v /= v.norm()
        lam = 0.0
        for _ in range(iters):
            hv = hessian_vector_product(model, loss_fn, x, y, v)
            for l, u in zip(eigvals, eigvecs):
                hv = hv - l * (u @ v) * u
            lam = (v @ hv).item()
            v = hv / (hv.norm() + 1e-12)
        eigvals.append(lam)
        eigvecs.append(v)
    return eigvals, eigvecs
