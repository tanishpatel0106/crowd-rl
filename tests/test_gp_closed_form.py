import numpy as np

from crowdrl.oracle.gp_closed_form import crowd_gp_policy, gp_policy
from crowdrl.oracle.riccati import LQProblem, null_basis, solve_lq


def _problem(seed=0, N=6, K=2):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(N, N)) * 0.01
    Sigma = A @ A.T + np.diag(rng.uniform(1e-4, 4e-4, N))
    B = rng.normal(size=(N, K)) * 1e-3
    return rng, Sigma, B, np.array([0.01, 0.2])


def test_gp_matches_riccati():
    rng, Sigma, B, Phi = _problem()
    gamma, lam, delta = 5.0, 50.0, 0.999
    sol = solve_lq(LQProblem(Sigma, B, Phi, lam * Sigma, gamma, delta))
    gp = gp_policy(Sigma, B, Phi, gamma, lam, delta)
    y, f = rng.normal(size=6), rng.normal(size=2)
    assert sol.residual < 1e-8
    np.testing.assert_allclose(sol.target(y, f), gp.target(y, f), atol=1e-10)


def test_crowd_gp_matches_riccati():
    """Spec result: forecast crowd flow enters GP exactly like an extra signal."""
    rng, Sigma, B, Phi = _problem(1)
    gamma, lam, delta, theta, a_q = 5.0, 50.0, 0.999, 0.5, 0.7
    sol = solve_lq(LQProblem(Sigma, B, Phi, lam * Sigma, gamma, delta, crowd=True, theta=theta, a_q=a_q))
    cg = crowd_gp_policy(Sigma, B, Phi, gamma, lam, delta, theta, a_q)
    y, f, q = rng.normal(size=6), rng.normal(size=2), rng.normal(size=6) * 0.1
    np.testing.assert_allclose(sol.target(y, f, q), cg.target(y, np.r_[f, q]), atol=1e-10)


def test_crowd_sign_asymmetry():
    """Heavy crowd buying today -> the oracle sells into it relative to no crowd."""
    rng, Sigma, B, Phi = _problem(2)
    sol = solve_lq(LQProblem(Sigma, B, Phi, np.diag(50 * np.diag(Sigma)), 5.0, 0.999, crowd=True, a_q=0.3))
    y, f = np.zeros(6), np.zeros(2)
    q = np.zeros(6)
    q[0] = 10.0
    assert sol.target(y, f, q)[0] < 0


def test_neutral_oracle_is_neutral():
    rng, Sigma, B, Phi = _problem(3)
    S = np.ones((6, 1))
    sol = solve_lq(LQProblem(Sigma, B, Phi, np.diag(50 * np.diag(Sigma)), 5.0, 0.999, neutrality=S, transient=True))
    x = sol.target(np.zeros(6), rng.normal(size=2), None, rng.normal(size=6) * 1e-3)
    assert abs(x.sum()) < 1e-9
    assert null_basis(S).shape == (6, 5)
