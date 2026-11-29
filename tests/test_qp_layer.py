import numpy as np
import pytest
import torch

from crowdrl.policy.qp_layer import CvxProjection, FastProjection


def _setup(N=12, E=4, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(N, 3)) * 0.01
    Sigma = A @ A.T + np.diag(np.full(N, 3e-4))
    S = np.zeros((N, 3))
    S[np.arange(N), np.arange(N) % 3] = 1
    return Sigma, np.linalg.cholesky(Sigma), S, E, N


@pytest.mark.parametrize("cls", [FastProjection, CvxProjection])
def test_projection_feasible(cls):
    Sigma, L, S, E, N = _setup()
    proj = cls(S, L)
    torch.manual_seed(0)
    ut = (torch.randn(E, N, dtype=torch.float64) * 50).requires_grad_(True)
    xp = torch.zeros(E, N, dtype=torch.float64)
    lim = torch.full((E, N), 20.0, dtype=torch.float64)
    u, _ = proj(ut, xp, lim, torch.tensor(15.0, dtype=torch.float64), torch.tensor(150.0, dtype=torch.float64))
    u.sum().backward()
    assert ut.grad is not None and torch.isfinite(ut.grad).all()
    x = (xp + u).detach().numpy()
    assert np.sqrt(np.einsum("ei,ij,ej->e", x, Sigma, x)).max() <= 15.0 + 1e-6
    assert np.abs(x).max() <= 20.0 + 1e-6
    assert np.abs(u.detach().numpy()).sum(1).max() <= 150.0 + 1e-6
    assert np.abs(x @ S).max() < 1e-8


def test_fast_projection_identity_when_feasible():
    Sigma, L, S, E, N = _setup()
    proj = FastProjection(S, L)
    u = torch.randn(E, N, dtype=torch.float64)
    u = u - (u @ torch.tensor(S)) @ torch.tensor(np.linalg.pinv(S))  # make neutral
    out, st = proj(u, torch.zeros(E, N, dtype=torch.float64), torch.full((E, N), 1e6, dtype=torch.float64),
                   torch.tensor(1e6, dtype=torch.float64), torch.tensor(1e6, dtype=torch.float64))
    np.testing.assert_allclose(out.numpy(), u.numpy(), atol=1e-8)
