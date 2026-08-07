"""Tests for the shared relative-binning PE driver core.

This code ran for months inside ``bin/run_bns_ce_pe.py`` and
``bin/run_td_phenomt_pe.py`` with no coverage at all -- it was not importable.
The targets here are a well-conditioned Gaussian rather than a waveform
likelihood, so the assertions are about the *machinery* (does the Newton solver
find a stationary point, does the production loop return coherent diagnostics)
and stay fast enough to belong in the default suite.
"""

import argparse

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpe.core.priors import JointPrior, Uniform
from jaxpe.core.problem import InferenceProblem
from jaxpe.drivers.relative_binning_pe import (
    _decimate,
    _make_kernel,
    eta_to_q,
    map_laplace,
    rank_normalized,
    run_pe,
)

MU = np.array([0.30, -0.20, 0.55, 0.10])
SIGMA = np.array([0.20, 0.35, 0.15, 0.40])


def _gaussian_problem():
    """Independent Gaussians well inside a wide uniform prior (no boundary effects)."""
    names = ("a", "b", "c", "d")
    prior = JointPrior({n: Uniform(low=-6.0, high=6.0) for n in names})
    mu, sigma = jnp.asarray(MU), jnp.asarray(SIGMA)

    def log_likelihood(p):
        x = jnp.stack([p[n] for n in names])
        return -0.5 * jnp.sum(((x - mu) / sigma) ** 2)

    return InferenceProblem(prior=prior, log_likelihood=log_likelihood)


def _args(**over):
    """A Namespace carrying exactly the 27 attributes run_pe documents.

    rhat_target is unreachable and max_minutes is effectively infinite, so the
    production loop always runs max_production_blocks blocks: the wall-clock break
    in run_pe would otherwise make the test's block count machine-dependent.
    """
    base = dict(
        kernel="hmc",
        seed=0,
        n_chains=8,
        step_size=0.5,
        n_leapfrog=4,
        warmup_leapfrog=4,
        friction=1.0,
        adapt_gain=1.0,
        target_acceptance=0.65,
        ensemble_metric=False,
        warmup_blocks=2,
        warmup_steps=4,
        equil_rounds=0,
        retune_blocks=0,
        flow_epochs=2,
        flow_layers=2,
        flow_width=8,
        flow_acc_target=0.65,
        flow_interval=8.0,
        flow_interval_wide=0.0,
        n_global=20,
        production_steps=4,
        thin=1,
        max_production_blocks=2,
        rhat_target=1e-9,
        ess_target=1e9,
        max_minutes=1e9,
    )
    base.update(over)
    return argparse.Namespace(**base)


# --------------------------------------------------------------------- small helpers
def test_eta_to_q_inverts_the_symmetric_mass_ratio():
    q = np.array([0.1, 0.35, 0.6, 0.85, 1.0])
    eta = q / (1.0 + q) ** 2
    np.testing.assert_allclose(np.asarray(eta_to_q(jnp.asarray(eta))), q, atol=1e-12)


def test_eta_to_q_gradient_is_finite_at_the_equal_mass_boundary():
    """The safe-where exists for this: sqrt(1-4*eta) has infinite slope at eta=1/4."""
    g = jax.grad(eta_to_q)(jnp.asarray(0.25))
    assert np.isfinite(float(g))
    # and just inside the boundary, where the true derivative is merely large
    assert np.isfinite(float(jax.grad(eta_to_q)(jnp.asarray(0.2499))))


def test_eta_to_q_clamps_above_the_physical_boundary():
    """eta > 1/4 is unphysical; the jnp.maximum clamp must return q = 1, not NaN."""
    assert float(eta_to_q(jnp.asarray(0.3))) == pytest.approx(1.0)


def test_decimate_never_exceeds_the_cap():
    for n in (1, 7, 150, 151, 1000):
        a = np.zeros((n, 3, 2))
        out = _decimate(a, 150)
        assert out.shape[0] <= 150
        assert out.shape[1:] == (3, 2)
    # already under the cap: returned untouched
    a = np.arange(20 * 3 * 2).reshape(20, 3, 2)
    np.testing.assert_array_equal(_decimate(a, 150), a)


def test_rank_normalized_is_shape_preserving_and_rank_only():
    rng = np.random.default_rng(0)
    xs = rng.normal(size=(40, 4, 3))
    z = rank_normalized(xs)
    assert z.shape == xs.shape
    # Blom scores depend only on ranks, so any strictly increasing remap is invariant
    np.testing.assert_allclose(rank_normalized(np.exp(xs)), z, atol=1e-12)
    # per-dimension scores are standardized and centred
    assert np.allclose(z.reshape(-1, 3).mean(axis=0), 0.0, atol=1e-12)
    assert np.all(np.abs(z.reshape(-1, 3).std(axis=0) - 1.0) < 0.1)


def test_rank_normalized_tames_a_heavy_tail():
    """The documented reason it exists: one wild outlier must not dominate."""
    xs = np.zeros((30, 2, 1))
    xs[:, :, 0] = np.random.default_rng(1).normal(size=(30, 2))
    xs[0, 0, 0] = 1e12
    z = rank_normalized(xs)
    assert np.abs(z).max() < 5.0


@pytest.mark.parametrize("name", ["hmc", "mala", "mmala", "uld", "random-walk"])
def test_make_kernel_builds_every_documented_kernel(name):
    cov = np.diag([0.04, 0.09])
    k = _make_kernel(name, 0.1, n_leapfrog=8, friction=1.0, cov=cov)
    assert float(k.step_size) == pytest.approx(0.1)


def test_make_kernel_rejects_an_unknown_name():
    with pytest.raises(ValueError, match="unknown --kernel"):
        _make_kernel("nuts", 0.1, n_leapfrog=8, friction=1.0, cov=np.eye(2))


# ------------------------------------------------------------------------ map_laplace
def test_map_laplace_finds_a_stationary_point_with_valid_curvature():
    problem = _gaussian_problem()
    y0 = np.zeros(4)
    y, cov, f = map_laplace(problem, y0)

    g = np.asarray(jax.grad(problem.log_posterior)(jnp.asarray(y)))
    assert np.max(np.abs(g)) < 1e-6, "Newton did not reach a stationary point"

    H = np.asarray(jax.hessian(problem.log_posterior)(jnp.asarray(y)))
    np.testing.assert_allclose(cov @ (-0.5 * (H + H.T)), np.eye(4), atol=1e-6)
    assert np.all(np.linalg.eigvalsh(cov) > 0), "Laplace covariance not PD"
    assert f == pytest.approx(float(problem.log_posterior(jnp.asarray(y))))


def test_map_laplace_recovers_the_gaussian_mode_and_width():
    """With a wide flat prior the mode is the likelihood mean and the Laplace
    covariance is diag(sigma^2) -- up to the prior's unconstrained-space Jacobian,
    which is why this is checked in physical space via the transform.

    The mode is not exactly MU: maximising in y adds the log-Jacobian's slope
    (1 - 2s) to the score, displacing the mode by ~sigma^2 (1-2s) / (dx/dy), which
    is ~1e-3 here. The tolerance is set above that, not below it.
    """
    problem = _gaussian_problem()
    y, cov, _ = map_laplace(problem, np.zeros(4))
    x = np.asarray(problem.prior.to_physical(jnp.asarray(y)))
    np.testing.assert_allclose(x, MU, atol=5e-3)

    # push the unconstrained covariance to physical space: J cov J^T
    J = np.asarray(jax.jacobian(problem.prior.to_physical)(jnp.asarray(y)))
    np.testing.assert_allclose(np.sqrt(np.diag(J @ cov @ J.T)), SIGMA, rtol=2e-2)


def test_map_laplace_never_decreases_the_log_posterior():
    """Backtracking accepts only strict improvement -- the property that keeps the
    search inside the starting mode's basin."""
    problem = _gaussian_problem()
    y0 = np.array([2.0, -1.5, 1.0, 2.5])
    f0 = float(problem.log_posterior(jnp.asarray(y0)))
    _, _, f = map_laplace(problem, y0)
    assert f > f0


# ------------------------------------------------------------------------------ run_pe
def test_run_pe_returns_coherent_diagnostics():
    problem = _gaussian_problem()
    args = _args()
    y_map, cov0, _ = map_laplace(problem, np.zeros(4))
    timings: dict = {}

    phys, lps, rhat, ess, converged, kernel = run_pe(problem, y_map, cov0, args, timings)

    n_dim = 4
    assert phys.ndim == 3 and phys.shape[1:] == (args.n_chains, n_dim)
    assert lps.shape == phys.shape[:2]
    assert rhat.shape == (n_dim,) and ess.shape == (n_dim,)
    assert np.all(np.isfinite(phys)) and np.all(np.isfinite(lps))
    assert np.all(rhat > 0) and np.all(ess > 0)
    assert converged is False  # rhat_target is deliberately unreachable
    assert float(kernel.step_size) > 0
    for k in ("warmup", "flow_fit", "equilibration", "production"):
        assert k in timings and timings[k] >= 0.0


def test_run_pe_recovers_the_posterior_mean():
    """The end-to-end check: the sampler must land on the right distribution.

    Tolerance is set from the sampler's own reported ESS rather than a magic
    number, so this stays meaningful if the block sizes below are ever retuned --
    but floored at 10% of the posterior width, because an over-optimistic ESS
    would otherwise turn this into a flaky test rather than a strict one.
    """
    problem = _gaussian_problem()
    args = _args(n_chains=32, production_steps=40, max_production_blocks=3, n_global=60)
    y_map, cov0, _ = map_laplace(problem, np.zeros(4))

    phys, _, _, ess, _, _ = run_pe(problem, y_map, cov0, args, {})
    flat = phys.reshape(-1, 4)
    sem = SIGMA / np.sqrt(np.maximum(np.asarray(ess), 1.0))
    tol = np.maximum(5.0 * sem, 0.1 * SIGMA)
    np.testing.assert_array_less(np.abs(flat.mean(axis=0) - MU), tol)
    np.testing.assert_allclose(flat.std(axis=0), SIGMA, rtol=0.35)


def test_run_pe_is_deterministic_under_a_fixed_seed():
    """Reproducibility is the property the benchmark ledgers depend on."""
    problem = _gaussian_problem()
    y_map, cov0, _ = map_laplace(problem, np.zeros(4))
    a, _, _, _, _, _ = run_pe(problem, y_map, cov0, _args(), {})
    b, _, _, _, _, _ = run_pe(problem, y_map, cov0, _args(), {})
    np.testing.assert_array_equal(a, b)


def test_run_pe_seed_actually_changes_the_chains():
    problem = _gaussian_problem()
    y_map, cov0, _ = map_laplace(problem, np.zeros(4))
    a, _, _, _, _, _ = run_pe(problem, y_map, cov0, _args(seed=0), {})
    b, _, _, _, _, _ = run_pe(problem, y_map, cov0, _args(seed=1), {})
    assert not np.array_equal(a, b)
