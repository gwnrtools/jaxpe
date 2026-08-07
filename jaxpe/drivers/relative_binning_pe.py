r"""Shared core of the relative-binning PE benchmark drivers.

``bin/run_bns_ce_pe.py`` (frequency domain, IMRPhenomD) and
``bin/run_td_phenomt_pe.py`` (time domain, IMRPhenomT) differed only in how they
build a likelihood. Everything downstream of that -- kernel construction, the
MAP+Laplace mode finder, and the warmup/equilibration/production loop with its
flow-assisted global moves and convergence diagnostics -- was duplicated
verbatim: 670 lines of function bodies whose functional difference was two
comments naming a benchmark ledger and one leftover debug ``print``. Compiled and
fingerprinted, all but ``map_laplace`` had byte-identical bytecode in both files.

This module holds that shared core. It lives in the library rather than in
``bin/`` so it is importable and testable; ``bin/`` has no test coverage.

Contract with the callers
-------------------------
``run_pe`` and ``_make_kernel`` read configuration off an ``argparse.Namespace``
rather than an explicit signature. That is deliberate -- the drivers expose ~40
tuning flags each and threading them individually would be worse -- but it is an
implicit interface, so it is written down here. ``run_pe(problem, y_map, cov0,
args, timings)`` reads exactly these 27 attributes:

    adapt_gain, ensemble_metric, equil_rounds, ess_target, flow_acc_target,
    flow_epochs, flow_interval, flow_interval_wide, flow_layers, flow_width,
    friction, kernel, max_minutes, max_production_blocks, n_chains, n_global,
    n_leapfrog, production_steps, retune_blocks, rhat_target, seed, step_size,
    target_acceptance, thin, warmup_blocks, warmup_leapfrog, warmup_steps

Both drivers define all 27. A new caller must too; a missing one surfaces as an
``AttributeError`` partway through a run, which is the cost of this design.

``timings`` is mutated in place: ``run_pe`` writes ``warmup``,
``warmup_first_block_incl_compile``, ``flow_fit``, ``equilibration`` and
``production`` into it.

``problem`` needs ``.log_posterior`` and ``.prior.to_physical`` (``run_pe`` returns
samples in physical parameters). ``map_laplace`` additionally needs the
log-posterior to be twice differentiable under ``jax.grad``/``jax.hessian``.

Note on ``--max-minutes``: the production loop breaks on elapsed wall clock, so a
run that hits the budget is *not* reproducible block-for-block. Set it beyond
reach and bound the run with ``--max-production-blocks`` when you need a
deterministic result.
"""

import time

import jax
import jax.numpy as jnp
import numpy as np

from jaxpe.diagnostics.stats import effective_sample_size, split_rhat
from jaxpe.kernels import (
    HMC,
    MALA,
    MMALA,
    ULD,
    RandomWalk,
    adapted_step_size,
    ensemble_cov,
    run_chains,
    with_updates,
)
from jaxpe.kernels.adaptation import TARGET_ACCEPTANCE

__all__ = ["eta_to_q", "map_laplace", "run_pe"]

TARGET_ACC_HMC = 0.75


def _make_kernel(name, step_size, *, n_leapfrog, friction, cov):
    """Dispatch to the selected jaxpe.kernels transition kernel.

    All five share the ``Kernel`` protocol (init/step/step_size), so this is
    the only place that needs to know each constructor's own knobs -- and,
    critically, each one's own *interpretation* of ``scale``. Only HMC's step
    actually does a matrix solve with it (momentum ~ L^{-T} v), so it alone can
    take the dense Cholesky factor and see the eta<->chirp-mass anti-correlation
    (97% here). MALA/ULD/RandomWalk's step functions use ``scale`` purely
    elementwise (``d * grad``, ``d * xi``) -- passing them a dense (n,n) matrix
    doesn't error quietly, it silently broadcasts into an (n, n)-shaped proposal
    and blows up downstream (found by hitting exactly this: a shape-mismatch
    crash inside the waveform call, several frames away from the real cause).
    So those three get the per-dimension marginal std instead -- correct, but it
    means they cannot exploit the anti-correlation the way HMC's dense mass can;
    that is a real, expected handicap for them on this posterior, not a bug.
    MMALA is the odd one out again: its step *does* do proper matrix solves, but
    via a raw covariance (``cov``) rather than a Cholesky factor (``scale``).
    """
    diag_scale = np.sqrt(np.diag(cov))
    if name == "hmc":
        return HMC(
            step_size=step_size, n_leapfrog=n_leapfrog, scale=np.linalg.cholesky(cov)
        )
    if name == "mala":
        return MALA(step_size=step_size, scale=diag_scale)
    if name == "mmala":
        # metric_fn=None + cov=<constant> is MMALA's own documented fallback,
        # "equivalent to dense-mass MALA" -- no per-point Fisher/metric estimator
        # exists in this pipeline, so this is NOT the full Riemannian variant.
        return MMALA(step_size=step_size, cov=cov)
    if name == "uld":
        return ULD(step_size=step_size, friction=friction, scale=diag_scale)
    if name == "random-walk":
        return RandomWalk(step_size=step_size, scale=diag_scale)
    raise ValueError(f"unknown --kernel {name!r}")


def eta_to_q(eta):
    """q = m2/m1 <= 1 from symmetric mass ratio; safe-where keeps grads finite at eta=1/4."""
    d2 = jnp.maximum(1.0 - 4.0 * eta, 0.0)
    delta = jnp.where(d2 > 0.0, jnp.sqrt(jnp.where(d2 > 0.0, d2, 1.0)), 0.0)
    return (1.0 - delta) / (1.0 + delta)


# ------------------------------------------------------------------------- sampling
DIAG_PER_BLOCK = 150  # rows each production block contributes to the diagnostics


def _decimate(a, n_max):
    """Stride ``a`` (n, n_chains, n_dim) down to at most ``n_max`` rows."""
    return a[:: max(1, a.shape[0] // max(1, n_max))][:n_max]


def rank_normalized(xs):
    """Blom normal scores per dimension (Vehtari et al. 2021, rank-normalized Rhat).

    The eta and spin posteriors pile on prior boundaries with exponential tails in
    unconstrained space; the plain variance-based split-Rhat is noisy-biased-high on
    such heavy-tailed marginals, while the rank-normalized version is not.
    """
    from scipy.stats import norm as _norm

    xs = np.asarray(xs)
    n, m, d = xs.shape
    flat = xs.reshape(-1, d)
    z = np.empty_like(flat)
    for j in range(d):
        r = np.argsort(np.argsort(flat[:, j], kind="stable"), kind="stable")
        z[:, j] = _norm.ppf((r + 0.625) / (flat.shape[0] + 0.25))
    return z.reshape(n, m, d)


def map_laplace(problem, y0, n_newton: int = 24, tol: float = 1e-9):
    """Unconstrained-space MAP near the fiducial, and its Laplace covariance.

    Damped Newton with eig-clipped curvature and backtracking line search, starting
    at the fiducial (trigger) point. Every accepted step strictly increases the
    log-posterior, so the search cannot leave the true mode's basin -- essential for
    a GW likelihood whose Mc direction is an oscillatory needle (sigma_y ~ 1e-4)
    surrounded by secondary ridges. The Hessian at the resulting *mode* is
    negative-definite, giving a valid dense metric ``inv(-H)``; a Hessian at an
    arbitrary nearby point badly misestimates this boundary-truncated posterior.
    """
    logp = jax.jit(problem.log_posterior)
    grad = jax.jit(jax.grad(problem.log_posterior))
    hess = jax.jit(jax.hessian(problem.log_posterior))

    def clipped_inv(H):
        w, V = np.linalg.eigh(-0.5 * (H + H.T))
        w = np.maximum(w, 1e-10 * np.max(np.abs(w)))
        return (V / w) @ V.T

    y = np.asarray(y0, float)
    f = float(logp(jnp.asarray(y)))
    for _ in range(n_newton):
        step = clipped_inv(np.asarray(hess(jnp.asarray(y)))) @ np.asarray(
            grad(jnp.asarray(y))
        )
        t, gain = 1.0, 0.0
        for _ in range(40):  # backtracking: accept only strict improvement
            f_new = float(logp(jnp.asarray(y + t * step)))
            if f_new > f:
                gain = f_new - f
                y, f = y + t * step, f_new
                break
            t *= 0.5
        if gain < tol:
            break
    cov = clipped_inv(np.asarray(hess(jnp.asarray(y))))
    return y, cov, f


def run_pe(problem, y_map, cov0, args, timings):
    # Mass matrix: MAP-Laplace covariance with an *eigenvalue* floor. The posterior
    # piles on the eta = 1/4 and spin = 0 prior edges, so its soft directions are
    # Exponential(~1) tails in unconstrained space (flat likelihood x e^-|y|
    # Jacobian) that the mode Hessian reports ~3x too narrow -- HMC then
    # random-walks the tails (measured tau ~ 30 steps, invariant under trajectory
    # length). Flooring the *soft eigenvalues* at 1 widens the tail directions
    # together with their correlated chirp-mass/spin compensations (the eigenbasis
    # is preserved), unlike a diagonal floor which dilutes the correlations and
    # collapses acceptance (measured), and unlike the ensemble covariance whose
    # chord-aligned long axis does the same (measured). Constrained directions
    # (eigenvalue < 0.1^2) are untouched.
    logp = problem.log_posterior
    n_dim = int(y_map.size)
    w, V = np.linalg.eigh(cov0)
    w_mass = np.where(w > 0.01, np.maximum(w, 1.0), w)
    print(
        f"mass eigen-sigmas: laplace {np.array2string(np.sqrt(w), precision=3)} -> "
        f"floored {np.array2string(np.sqrt(w_mass), precision=3)}"
    )
    cov_floored = (V * w_mass) @ V.T
    L0 = np.linalg.cholesky(cov_floored)
    L_init = np.linalg.cholesky(cov0)  # chain init stays tight around the MAP
    key = jax.random.PRNGKey(args.seed)
    key, k0 = jax.random.split(key)
    # tight (0.3 sigma) Laplace ball: a wider ball drops chains onto secondary
    # ripples of the oscillatory matched-filter likelihood (measured: ~10% of
    # chains stuck at Delta lnL ~ -3700 with a 1 sigma ball), and HMC cannot
    # cross back; residual stragglers are re-seeded after warmup below.
    y0 = jnp.asarray(y_map)[None, :] + 0.3 * (
        jax.random.normal(k0, (args.n_chains, n_dim)) @ jnp.asarray(L_init).T
    )
    kernel = _make_kernel(
        args.kernel,
        args.step_size,
        n_leapfrog=args.warmup_leapfrog,
        friction=args.friction,
        cov=cov_floored,
    )
    # HMC's target is measured on THIS posterior -- see the calling driver's
    # ledger under docs/ongoing/. The other three adjusted kernels use
    # jaxpe.kernels.adaptation's literature defaults, not independently
    # benchmarked here, unless overridden. ULD has no
    # target at all (has_accept_prob=False, not in TARGET_ACCEPTANCE) -- target_acc
    # is simply never read for it (see the has_accept_prob guards below).
    target_acc = None
    if args.kernel == "hmc":
        target_acc = TARGET_ACC_HMC
    elif kernel.has_accept_prob:
        target_acc = args.target_acceptance or TARGET_ACCEPTANCE[type(kernel).__name__]
    if not kernel.has_accept_prob:
        friction_note = (
            f" and friction {float(kernel.friction):.3g}"
            if hasattr(kernel, "friction")
            else ""
        )
        print(
            f"{args.kernel}: no MH step -- step_size {float(kernel.step_size):.3g}"
            f"{friction_note} are held fixed for the whole run (no acceptance-based "
            "adaptation); the kept posterior carries an O(step_size^2) "
            "discretization bias by construction, per jaxpe/kernels/uld.py"
        )
    to_phys = jax.jit(jax.vmap(problem.prior.to_physical))

    # ---- warmup: Robbins-Monro step size; the dense Laplace mass stays frozen ----
    # The posterior is a *curved* narrow valley: replacing the mass with the ensemble
    # (marginal) covariance points the long axis along the chord and collapses the
    # acceptance (measured, twice). The Laplace mass respects the local geometry;
    # exploration along the valley comes from long leapfrog trajectories, which bend
    # with the gradient and follow the curve.
    t0 = time.perf_counter()
    accs = []
    buffer = []
    log_eps = []
    for block in range(args.warmup_blocks):
        key, k = jax.random.split(key)
        states, ys, _, infos = run_chains(
            k, kernel, logp, y0, args.warmup_steps, thin=3
        )
        y0 = states.x
        acc = float(jnp.mean(infos.accepted))
        accs.append(acc)
        # ULD has no MH step (has_accept_prob=False): acc is always 1.0 and
        # would drive step_size to its upper clip, so step_size/friction are held
        # fixed at their user-supplied values for the whole run instead (see the
        # note printed above).
        if kernel.has_accept_prob:
            if block >= args.warmup_blocks // 2:  # post-transient iterates only
                log_eps.append(np.log(float(kernel.step_size)))
            # Robbins-Monro gain > 1: what matters for decorrelation is the integration
            # time T = eps * n_leapfrog, so a short-trajectory kernel needs a
            # proportionally larger eps. The default gain of 1.0 moves log(eps) by only
            # (acc - target) per block -- at most ~1.3x -- so a warmup of a few blocks
            # starting far from the target never arrives: measured acceptance stayed at
            # 0.98 (eps ~4x too small, T ~5x short), which starves the flow's training
            # data and stalls everything downstream. The gain is a property of the
            # schedule length, not of the source, so this carries across injections.
            kernel = with_updates(
                kernel,
                step_size=adapted_step_size(
                    kernel.step_size, acc, target_acc, gamma=args.adapt_gain
                ),
            )
        if block >= 1:  # skip the pre-adaptation transient
            buffer.append(np.asarray(ys).reshape(-1, n_dim))
        if block == 0:
            timings["warmup_first_block_incl_compile"] = time.perf_counter() - t0

    # Averaged iterate, not the last one. A gain large enough to reach the target
    # in a few blocks also overshoots, and the final iterate is then wherever the
    # oscillation happened to stop -- measured across identical runs: eps landing
    # at 0.33 (13 production blocks), 0.36 (34) and 0.15 (28), i.e. run-to-run
    # spread of 7-14 minutes from warmup noise alone. Averaging log(eps) over the
    # post-transient blocks is the standard stochastic-approximation fix (Polyak
    # averaging; Stan does the same inside dual averaging) and costs nothing.
    if log_eps:
        kernel = with_updates(kernel, step_size=float(np.exp(np.mean(log_eps))))
    timings["warmup"] = time.perf_counter() - t0

    # re-seed chains stranded on negligible-weight secondary ripples (posterior
    # weight e^-20 or less) at healthy chain positions; production restarts from
    # these initial conditions, so the kept chains remain exactly Markovian.
    lp0 = np.asarray(states.log_prob)
    stuck = lp0 < np.median(lp0) - 20.0
    if stuck.any():
        key, k = jax.random.split(key)
        healthy = np.nonzero(~stuck)[0]
        repl = np.asarray(
            jax.random.choice(k, jnp.asarray(healthy), (int(stuck.sum()),))
        )
        idx = np.arange(stuck.size)
        idx[np.nonzero(stuck)[0]] = repl
        y0 = jnp.asarray(np.asarray(y0)[idx])
    print(
        f"warmup: {args.warmup_blocks} x {args.warmup_steps} steps, "
        f"acceptance {accs[0]:.2f} -> {accs[-1]:.2f}, "
        f"step_size {float(kernel.step_size):.3g}, "
        f"re-seeded {int(stuck.sum())} stuck chains  [{timings['warmup']:.1f}s]"
    )

    # ---- flow fit: global independence proposals for the residual slow modes ----
    # HMC alone leaves tau ~ 30 steps along the boundary-tail directions (the flat
    # spin-difference and the eta/spin pileups) whatever the mass matrix or
    # trajectory length -- a positional funnel no fixed metric fixes. The repo's
    # flow-based independence proposals attack exactly this: an accepted global
    # move resets the chain's memory entirely. Training data are subsampled to a
    # fixed size so fit_flow compiles once and refits are cheap.
    from jaxpe.flows import fit_flow, make_flow
    from jaxpe.sampler.global_local import _global_block

    n_train = 16384

    def flow_train_set(k):
        data = np.concatenate(buffer)
        idx = np.asarray(jax.random.choice(k, data.shape[0], (n_train,), replace=True))
        return jnp.asarray(data[idx])

    t0 = time.perf_counter()
    key, k_make, k_fit = jax.random.split(key, 3)
    # RQ-spline interval: outside it the transform is the IDENTITY, so the far
    # tails are proposed as-if Gaussian. The eta -> 1/4 and spin -> 0 pileups
    # give Exponential(~1) tails in unconstrained space, and those tails are the
    # measured laggard -- spin1z is the last direction to clear the Rhat gate in
    # every run. Raising 5 -> 8 already helped (see the ledger); exposed here so
    # the rest of the range is testable rather than assumed.
    flow = make_flow(
        k_make,
        n_dim,
        interval=args.flow_interval,
        flow_layers=args.flow_layers,
        nn_width=args.flow_width,
    )
    flow, losses = fit_flow(
        k_fit, flow, flow_train_set(k_fit), n_epochs=args.flow_epochs, batch_size=512
    )
    # Optional SECOND flow with a wider spline interval, used as a cycled kernel in
    # production (see the production loop). Fitted on the same training set, so the
    # only difference is proposal reach.
    flow_wide = None
    if args.flow_interval_wide > 0.0:
        key, k_makew, k_fitw = jax.random.split(key, 3)
        flow_wide = make_flow(
            k_makew,
            n_dim,
            interval=args.flow_interval_wide,
            flow_layers=args.flow_layers,
            nn_width=args.flow_width,
        )
        flow_wide, losses_w = fit_flow(
            k_fitw,
            flow_wide,
            flow_train_set(k_fitw),
            n_epochs=args.flow_epochs,
            batch_size=512,
        )
    timings["flow_fit"] = time.perf_counter() - t0
    wide_note = (
        f", wide(interval {args.flow_interval_wide:g}) loss {losses_w[-1]:.3f}"
        if flow_wide is not None
        else ""
    )
    print(f"flow fit: loss {losses[-1]:.3f}{wide_note}  [{timings['flow_fit']:.1f}s]")

    # ---- equilibration: bootstrap the flow, and reach stationarity, BEFORE the
    # kept series starts ----
    # Two problems solved in one loop, both measured on this problem:
    #  (1) Chains launch from a 0.3-sigma ball, so the ensemble must expand to the
    #      posterior width. That transient, if it lands in the kept series, makes
    #      split-Rhat measure leftover burn-in rather than the sampler.
    #  (2) The flow is only as good as the samples it was trained on, and warmup
    #      alone gives a poor one (measured: global acceptance 0.18, Rhat starting
    #      at 1.41 and needing 21 blocks). But flow quality is self-improving --
    #      proposals from a mediocre flow still spread the chains, and refitting on
    #      the spread gives a better flow.
    # So: alternate discarded global blocks with refits until acceptance clears the
    # target. Everything here is thrown away, so this adaptation cannot perturb the
    # stationary distribution at all, and production then starts from equilibrated
    # chains with a flow good enough to decorrelate them in a single block.
    t0 = time.perf_counter()
    n_global_equil = getattr(args, "n_global_equil", None) or args.n_global
    logp0 = jax.vmap(logp)(y0)
    eq_accs = []
    eq_spread = []
    for rnd in range(args.equil_rounds):
        key, k_eq, k_fit = jax.random.split(key, 3)
        y0, logp0, gys, glps, eq_acc = _global_block(
            flow, k_eq, y0, logp0, logp, n_global_equil
        )
        eq_accs.append(float(eq_acc))
        # Keep only draws that are actually in the posterior bulk before using them
        # to estimate a metric. A handful of chains stranded on the likelihood's
        # secondary ripples sit tens of sigma away in the chirp-mass direction, and
        # a plain covariance over them inflates that direction by ~40x -- which is
        # what silently produced 0.00 local acceptance. A log-posterior cut is the
        # natural filter and costs nothing (the draws are already computed).
        # Interleaving a discarded LOCAL block after each global one was tried here,
        # on the theory that the ensemble is over-dispersed because the chains expand
        # under flow proposals alone with nothing pulling them back onto the tight
        # chirp-mass ridge. Measured: it does not work. sigma_y(Mc) went 7.0e-4 ->
        # 6.6e-4 against a true ~1.6e-5, the metric was still rejected by the guard
        # below, and it cost +35 s of equilibration and 8 extra production blocks
        # (8.39 min vs 6.14). Do not re-add it.
        g = np.asarray(gys)[::4].reshape(-1, n_dim)
        lp = np.asarray(glps)[::4].reshape(-1)
        eq_spread.append(np.vstack([g[lp > np.median(lp) - 10.0], np.asarray(y0)]))
        if float(eq_acc) >= args.flow_acc_target:
            break
        # Refit on the spread the flow just produced, thinned (adjacent
        # independence-MH draws repeat whenever a proposal is rejected) -- and
        # DISCARD the warmup samples on the first round. Warmup chains are still
        # expanding out of the 0.3-sigma ball, so their spread understates the
        # posterior; a flow fitted to them proposes too narrowly, which is exactly
        # what stalls independence MH in the tails (a chain out where q << p
        # rejects for long stretches, and that shows up as between-chain variance
        # that Rhat cannot distinguish from non-convergence). Training only on
        # flow-generated spread breaks that feedback loop.
        gs = np.asarray(gys)[::4].reshape(-1, n_dim)
        buffer = ([] if rnd == 0 else buffer)[-16:] + [gs]
        flow, _ = fit_flow(
            k_fit,
            flow,
            flow_train_set(k_fit),
            n_epochs=args.flow_epochs,
            batch_size=512,
        )
    # Re-tune the step size for the EQUILIBRATED ensemble. Warmup tuned it while
    # the chains were still bunched near the mode; once they occupy the full
    # posterior -- including the boundary tails, where the curvature differs --
    # that step size is far too large (measured: production acceptance falling to
    # 0.21-0.42 against a 0.75 target, i.e. most gradient work discarded). These
    # blocks are also thrown away, so the adaptation is free of any stationarity
    # concern.
    # ---- re-tune the step size against the EQUILIBRATED chains ----
    # This is the single largest sampler-side win of the speed work (10.56 -> 6.16
    # min) and it is the block below, not the metric swap above it. Warmup adapts eps
    # while the chains are still inside the 0.3-sigma init ball, where the curvature
    # is not the curvature they will actually see; measured, that left production
    # running at 0.94-0.96 acceptance, i.e. eps far too small and nearly all of the
    # gradient work buying no displacement. Re-tuning here -- same 0.75 target, just
    # evaluated where the chains now are -- is what makes n_leapfrog=32 viable:
    # per-block cost 15 s -> 7.5 s at essentially unchanged block count (28 -> 25).
    #
    # NOTE this is NOT the failed "re-tune to a higher acceptance" experiment; that
    # one changed the target. Here the target is unchanged and only the evaluation
    # point moves.
    #
    # ---- the metric swap below is retained but rarely survives its guard ----
    # The MAP-Laplace covariance is the curvature at the mode, and this posterior is
    # badly non-Gaussian there: the eta -> 1/4 and spin -> 0 pileups give heavy
    # tails, so the mode is sharper than the actual spread -- measured at 3.8-5.4x
    # too narrow per physical marginal. But that ratio is nearly UNIFORM across
    # directions, and a uniform under-scaling of the mass matrix is exactly what the
    # step size absorbs; only the anisotropy matters for preconditioning, and it
    # spans <1.4x here. So this was a much smaller lever than it first appeared, and
    # the eps re-tune above captured essentially all of the available gain.
    # In practice the guard below fires on every run measured so far and reverts to
    # the Laplace metric: the equilibration ensemble is ~40x over-dispersed in the
    # chirp-mass direction (the tightest by five orders of magnitude), so a
    # covariance built from it sends every trajectory off the ridge.
    acc_rt = None
    laplace_chol = np.asarray(L0)
    # The ensemble-metric swap below is an HMC-specific finding (measured on this
    # posterior; see the calling driver's ledger under docs/ongoing/) -- not
    # extended to the other four kernels without their own evidence.
    if args.kernel == "hmc" and eq_spread and args.ensemble_metric:
        # ONLY the final round. Averaging over all of them mixes in the early
        # rounds, when the chains were still spreading and the flow was still poor,
        # and that inflates the tightest direction catastrophically: measured, the
        # all-rounds estimate put sigma_y(chirp mass) at 6.4e-4 against a true
        # 1.6e-5 (39x too wide), so every leapfrog trajectory left the chirp-mass
        # ridge and local acceptance sat at exactly 0.00 for the whole run.
        cov_ens = np.asarray(ensemble_cov(jnp.asarray(eq_spread[-1])))
        kernel = HMC(
            step_size=args.step_size,
            n_leapfrog=args.n_leapfrog,
            scale=np.linalg.cholesky(cov_ens),
        )
        print(
            "metric -> equilibrated ensemble covariance; sigma_y "
            f"{np.array2string(np.sqrt(np.diag(cov_ens)), precision=3)}"
        )
    log_eps_rt = []
    for i in range(args.retune_blocks):
        key, k = jax.random.split(key)
        states, _, _, infos = run_chains(k, kernel, logp, y0, args.warmup_steps, thin=8)
        y0 = states.x
        acc_rt = float(jnp.mean(infos.accepted))
        if kernel.has_accept_prob:  # ULD: fixed step_size, see the warmup note above
            kernel = with_updates(
                kernel,
                step_size=adapted_step_size(
                    kernel.step_size, acc_rt, target_acc, gamma=args.adapt_gain
                ),
            )
            if i >= args.retune_blocks // 2:
                log_eps_rt.append(np.log(float(kernel.step_size)))
    if log_eps_rt:  # averaged iterate again, same reason as in warmup
        kernel = with_updates(kernel, step_size=float(np.exp(np.mean(log_eps_rt))))
    # Guard: a metric bad enough to kill local acceptance makes the run silently
    # flow-only, which loses the local moves that cover wherever the flow is wrong.
    # Fall back to the (conservative, too-narrow but valid) Laplace metric. HMC-only,
    # same reason as the swap above (rebuilds an HMC(...) with the Laplace scale).
    if (
        args.kernel == "hmc"
        and acc_rt is not None
        and acc_rt < 0.05
        and args.ensemble_metric
    ):
        print(
            f"  local acceptance {acc_rt:.2f} after retune -> reverting to the "
            "Laplace metric"
        )
        kernel = HMC(
            step_size=args.step_size,
            n_leapfrog=args.n_leapfrog,
            scale=laplace_chol,
        )
        # KNOWN INCONSISTENCY: this fallback loop keeps the final Robbins-Monro
        # iterate, where the loop above averages log(eps) over its second half. The
        # averaging exists because the final iterate oscillates enough to swing run
        # times (measured, in warmup: 13/34/28 blocks across identical runs). Since
        # the guard fires on every run so far, THIS is the path actually taken, so
        # the benchmark numbers come from an unaveraged iterate. In practice it has
        # been stable (6.14 / 6.16 min back to back, identical Rhat and ESS), so it
        # is left alone rather than changed underneath the recorded measurements;
        # averaging it is a separate change that needs its own A/B.
        for i in range(args.retune_blocks):
            key, k = jax.random.split(key)
            states, _, _, infos = run_chains(
                k, kernel, logp, y0, args.warmup_steps, thin=8
            )
            y0 = states.x
            acc_rt = float(jnp.mean(infos.accepted))
            kernel = with_updates(
                kernel,
                step_size=adapted_step_size(
                    kernel.step_size, acc_rt, TARGET_ACC_HMC, gamma=args.adapt_gain
                ),
            )
    logp0 = jax.vmap(logp)(y0)
    timings["equilibration"] = time.perf_counter() - t0
    retune_note = (
        ""
        if acc_rt is None
        else f"; re-tuned step_size -> {float(kernel.step_size):.3g} (acc {acc_rt:.2f})"
    )
    print(
        f"equilibration: {len(eq_accs)} discarded flow rounds x {n_global_equil}, "
        f"acceptance {' -> '.join(f'{a:.2f}' for a in eq_accs)}{retune_note}  "
        f"[{timings['equilibration']:.1f}s]"
    )

    # ---- production: adaptation frozen, convergence-gated blocks ----
    # Each block: a local kernel block (HMC by default; --kernel selects another
    # jaxpe.kernels transition kernel), then n_global flow independence-MH steps.
    # The step size cycles +-13% across blocks: fixed-length leapfrog can resonate
    # (periodic orbits alias the trajectory endpoints), and varying eps between
    # blocks -- each block a fixed, valid kernel -- breaks the resonance without
    # recompiling (eps is a traced array, n_leapfrog is static).
    # Convergence gate. The kept series mixes long-trajectory HMC segments
    # (within-chain tau ~ 15 kept samples along the boundary tails) with flow
    # independence blocks. Split-Rhat on the raw series has a finite-length floor
    # of ~sqrt(1 + 4 tau / n) from that autocorrelation -- it re-measures tau, not
    # convergence -- so the between-chain agreement is certified on the *global
    # subseries* (near-independent draws, tau ~ 1/p_accept), together with the
    # Geyer ESS of the full series (which does account for autocorrelation) and
    # the absence of stuck chains. The raw-series Rhat is reported for reference.
    t0 = time.perf_counter()
    kept, kept_lp = [], []
    diag, diag_glob = [], []
    rhat = np.full(n_dim, np.inf)
    rhat_raw = np.full(n_dim, np.inf)
    ess = np.zeros(n_dim)
    # Switch to the production trajectory length. The step size adapted during
    # warmup carries over unchanged because leapfrog acceptance is governed by the
    # per-step discretization error, i.e. by eps, not by how many steps are taken --
    # so eps can be tuned cheaply at short L and then spent on long trajectories.
    # Long ones are what this posterior needs: in the diffusive regime the cost to
    # decorrelate scales as T_c^2 / T, so *increasing* the integration time
    # T = eps * L lowers total cost (measured: L 32 -> 96 cut 40 blocks to 13).
    # n_leapfrog is a static field, so this is a rebuild rather than an update.
    # HMC-only: the other four kernels have no trajectory length to switch, so
    # they simply continue with the kernel already tuned in the retune phase.
    if args.kernel == "hmc":
        kernel = HMC(
            step_size=float(kernel.step_size),
            n_leapfrog=args.n_leapfrog,
            scale=kernel.scale,
        )
    eps_prod = float(kernel.step_size)
    # Fixed-length leapfrog can resonate (periodic orbits alias the trajectory
    # endpoints), so eps is cycled +-13% across blocks to break it without
    # recompiling -- HMC-only; the other kernels have no such resonance to avoid,
    # so their step_size just stays at eps_prod every block.
    eps_cycle = (1.0, 0.93, 1.07, 0.97) if args.kernel == "hmc" else (1.0,)
    flow_prev, g_acc_ref = None, None
    for block in range(args.max_production_blocks):
        kernel = with_updates(
            kernel, step_size=eps_prod * eps_cycle[block % len(eps_cycle)]
        )
        key, k_loc, k_glob, k_fit = jax.random.split(key, 4)
        states, ys, lps, infos = run_chains(
            k_loc, kernel, logp, y0, args.production_steps, thin=args.thin
        )
        y0, logp0 = states.x, states.log_prob
        # ONE device->host transfer per array per block. These were previously
        # fetched up to three times each (kept, diag, diag_glob), and the global
        # block is ~2.4 MB, so the duplicates were pure copy plus a sync point.
        ys_np = np.asarray(ys)
        kept.append(ys_np)
        kept_lp.append(np.asarray(lps))

        if flow_wide is None:
            y0, logp0, gys, glps, g_acc = _global_block(
                flow, k_glob, y0, logp0, logp, args.n_global
            )
            gys = np.asarray(gys)
            glps = np.asarray(glps)
            kept.append(gys)
            kept_lp.append(glps)
        else:
            # CYCLE two independence-MH kernels instead of picking one spline
            # interval. Measured: a wide interval reaches the Exponential(~1)
            # boundary tails and cuts the block count hard (25 -> 8 at one seed),
            # but collapses acceptance to ~0.1, and at that acceptance whether the
            # useful jumps land early is luck -- seed 42 gave 3.87 min and seed 7
            # gave 10.71 min on the identical configuration. The narrow flow keeps
            # acceptance healthy and the run reproducible; the wide one supplies
            # the rare long jumps. Cycling is exact: each sub-block is a valid
            # independence-MH kernel targeting the posterior, and a composition of
            # posterior-invariant kernels is posterior-invariant -- no mixture
            # density and no reweighting needed.
            k_gn, k_gw = jax.random.split(k_glob)
            n_half = args.n_global // 2
            y0, logp0, gys_n, glps_n, g_acc = _global_block(
                flow, k_gn, y0, logp0, logp, n_half
            )
            y0, logp0, gys_w, glps_w, g_acc_w = _global_block(
                flow_wide, k_gw, y0, logp0, logp, args.n_global - n_half
            )
            gys = np.concatenate([np.asarray(gys_n), np.asarray(gys_w)])
            glps = np.concatenate([np.asarray(glps_n), np.asarray(glps_w)])
            kept.append(gys)
            kept_lp.append(glps)
        if flow_prev is not None:
            # first block on a fresh refit: revert it if acceptance collapsed
            # (a single bad refit poisoned two blocks at acc 0.07, measured);
            # freezing the flow outright is worse -- a mediocre early flow then
            # never improves and one slow direction stalls Rhat (also measured)
            if float(g_acc) < max(0.25, 0.6 * g_acc_ref):
                flow = flow_prev
            flow_prev = None

        # Diagnostics run on stride-subsampled series (thinning cannot raise Rhat,
        # and the ESS of a thinned series is a conservative lower bound against the
        # target). Each block is decimated ON ARRIVAL and only the small decimated
        # pieces are concatenated: re-concatenating the whole kept stack every
        # block is O(n^2) over the run and was costing seconds per block by the
        # time the series was long.
        # Map each block to PHYSICAL space once, on arrival, and stash the mapped
        # piece. Previously to_phys ran over the whole accumulated decimated stack
        # every block -- O(n^2) across a run, re-transforming samples that had
        # already been transformed up to 25 times. to_phys is elementwise, so
        # transform-then-concatenate is identical to concatenate-then-transform.
        def _phys(a):
            return np.asarray(to_phys(jnp.asarray(a.reshape(-1, n_dim)))).reshape(
                a.shape
            )

        g_dec = _decimate(gys, DIAG_PER_BLOCK)  # decimated once, used twice
        diag.append(_phys(_decimate(ys_np, DIAG_PER_BLOCK // 4)))
        diag.append(_phys(g_dec))
        diag_glob.append(diag[-1])  # same physical array, not a second transform
        phys = np.concatenate(diag)
        phys_glob = np.concatenate(diag_glob)
        rhat = split_rhat(rank_normalized(phys_glob))
        rhat_raw = split_rhat(rank_normalized(phys))
        ess = effective_sample_size(phys)
        elapsed = time.perf_counter() - t0
        lp_now = np.asarray(logp0)
        n_stuck = int((lp_now < np.median(lp_now) - 20.0).sum())
        print(
            f"production block {block + 1}: acc {float(jnp.mean(infos.accepted)):.2f}, "
            f"global acc {float(g_acc):.2f}"
            + (f"/{float(g_acc_w):.2f}w" if flow_wide is not None else "")
            + ", "
            f"rank-Rhat(glob) {np.array2string(rhat, precision=4)}, "
            f"raw-Rhat max {rhat_raw.max():.4f}, "
            f"min ESS {ess.min():.0f}, stuck {n_stuck}  [{elapsed:.1f}s]"
        )
        if (
            rhat.max() < args.rhat_target
            and ess.min() >= args.ess_target
            and n_stuck == 0
        ):
            break
        if elapsed > args.max_minutes * 60.0:
            print("WARNING: production wall-clock budget exhausted before convergence")
            break
        # refit on fresher samples (constant shapes: no recompilation);
        # every other block only, with more epochs over a wider window --
        # frequent small refits on a short window destabilize the proposal
        # (measured: global acceptance swinging 0.18-0.52). The pre-refit flow
        # is retained so the revert guard above can undo a poisoned refit.
        buffer.append(np.asarray(ys).reshape(-1, n_dim))
        buffer = buffer[-16:]
        if block % 4 == 3:
            flow_prev, g_acc_ref = flow, float(g_acc)
            flow, _ = fit_flow(
                k_fit, flow, flow_train_set(k_fit), n_epochs=15, batch_size=512
            )
            if flow_wide is not None:
                # refit the wide flow on the same fresh window. No revert guard on
                # this one: its acceptance is expected to be low by construction, so
                # the guard's "acceptance collapsed" test cannot distinguish a bad
                # refit from normal operation. The narrow kernel is what carries
                # reproducibility, and it keeps its guard.
                key, k_fitw = jax.random.split(key)
                flow_wide, _ = fit_flow(
                    k_fitw,
                    flow_wide,
                    flow_train_set(k_fitw),
                    n_epochs=15,
                    batch_size=512,
                )
    timings["production"] = time.perf_counter() - t0

    ally = np.concatenate(kept)
    lps = np.concatenate(kept_lp)
    phys = np.asarray(to_phys(jnp.asarray(ally.reshape(-1, n_dim)))).reshape(ally.shape)
    converged = bool(rhat.max() < args.rhat_target and ess.min() >= args.ess_target)
    return phys, lps, rhat, ess, converged, kernel
