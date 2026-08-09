"""GPry backend for the jaxpe surrogate-engine seam.

Wraps ``gpry.Runner`` (pinned optional dependency; ``pip install jaxpe[surrogate]``)
behind :class:`~jaxpe.surrogate.engine.SurrogateEngine`. GPry supplies the GP
regressor, the acquisition engine (NORA/BatchOptimizer), the SVM infinities
classifier, convergence criteria, MPI-parallel truth evaluation and checkpointing --
none of which we reimplement (design note, D4).

The likelihood passed in is an opaque host-side callable ``loglike(x) -> float`` over
the *intrinsic* parameter vector -- typically
``ModesNetworkLikelihood.log_marginal_likelihood_full`` composed with an external
waveform model, or a jaxpe case-(1) model treated as a pseudo-black-box for
validation. It must never be jitted or traced.
"""

import numpy as np

from .engine import SurrogateSamples


class GPryEngine:
    """Active-learning surrogate of an expensive log-likelihood, via GPry.

    Parameters
    ----------
    loglike
        ``(d,) -> float`` log-likelihood over the (intrinsic) parameters. Called
        hundreds-to-thousands of times; host-side Python only.
    bounds
        ``{name: (low, high)}`` (ordered) or a (d, 2) array of prior bounds; the
        prior is uniform within them (transform parameters upstream if not).
    checkpoint, load_checkpoint
        Passed to ``gpry.Runner``; ``load_checkpoint`` is required by GPry whenever
        ``checkpoint`` is set ("resume" or "overwrite").
    options
        Extra ``gpry.Runner`` keyword arguments (surrogate/acquisition/convergence
        specifications) passed through verbatim.
    """

    def __init__(
        self,
        loglike,
        bounds,
        checkpoint: str | None = None,
        load_checkpoint: str = "resume",
        verbose: int = 1,
        options: dict | None = None,
        jax_acquisition: bool = False,
        acquisition: str | dict | None = None,
        max_restarts: int = 2,
    ):
        from gpry import Runner  # deferred: optional dependency
        from gpry.gp_acquisition import GPAcquisitionError

        self._Runner = Runner
        self.max_restarts = max_restarts
        # Shared by run() and sample() -- both call into UltraNest-backed MC sampling
        # (Runner.run()'s own internal convergence-check sampling, and
        # Runner.generate_mc_sample() directly) and can hit the same transient
        # UltraNest draw failures; see run()'s docstring.
        self._transient_errors = (GPAcquisitionError, np.linalg.LinAlgError, FloatingPointError)

        if isinstance(bounds, dict):
            self.names = tuple(bounds)
            bounds_arr = np.asarray([list(bounds[n]) for n in self.names], dtype=float)
            params = list(self.names)
        else:
            bounds_arr = np.asarray(bounds, dtype=float)
            self.names = tuple(f"x_{i + 1}" for i in range(len(bounds_arr)))
            params = None
        if bounds_arr.ndim != 2 or bounds_arr.shape[1] != 2:
            raise ValueError(f"bounds must be (d, 2); got {bounds_arr.shape}")

        kwargs = dict(options or {})
        if checkpoint is not None:
            kwargs.update(checkpoint=checkpoint, load_checkpoint=load_checkpoint)

        # Acquisition selection. Default (None + jax_acquisition=False) leaves GPry on
        # its native NORA nested-sampling acquisition. ``acquisition`` selects a native
        # GPry acquisition class by name/spec -- notably ``"BatchOptimizer"``, the
        # gradient-multistart L-BFGS optimizer over the analytic acquisition gradient
        # (design-doc Option 2: far fewer surrogate evals than a per-iteration NORA NS).
        # ``jax_acquisition`` (the experimental JAX/BlackJAX NORA) takes precedence and
        # is mutually exclusive with an explicit ``acquisition``.
        if jax_acquisition and acquisition is not None:
            raise ValueError(
                "Pass only one of jax_acquisition=True or acquisition=...; "
                "they both set the GPry acquisition and would conflict."
            )
        if jax_acquisition:
            from .jax_acquisition import JAXNORA

            kwargs["gp_acquisition"] = JAXNORA(
                bounds_arr, sampler="blackjax", verbose=verbose
            )
        elif acquisition is not None:
            kwargs["gp_acquisition"] = acquisition

        self._runner_kwargs = dict(
            bounds=bounds_arr, params=params, verbose=verbose, **kwargs
        )
        self._loglike = loglike
        self.runner = Runner(loglike, **self._runner_kwargs)

    def run(self) -> dict:
        """Run acquisition-training-convergence to completion; return diagnostics.

        GPry's NORA acquisition samples via UltraNest, which GPry deliberately does
        *not* seed (own TODO/warning: "Seeded runs are not supported for UltraNest" --
        it would require passing our RNG into UltraNest's legacy global-``np.random``
        API, which GPry avoids). UltraNest's own randomness is therefore governed by
        whatever numpy's global RNG state happens to be, independent of our seed --
        confirmed directly: two back-to-back, otherwise-identical CLI invocations of
        the same failing low-SNR injection did not fail identically -- one raised
        ``LinAlgError`` ("Distances are not positive", UltraNest's region-bootstrap
        enlargement), the other ``FloatingPointError`` ("not enough live points to
        compute variance", a sibling UltraNest region-update path) -- unlike GPry's
        own GPAcquisitionError, which *is* seeded and reproduced deterministically
        pre-fix. All three share the same underlying trigger (a near-degenerate/flat
        likelihood surface producing near-duplicate points), differing only in which
        internal check catches it -- but only GPAcquisitionError had any retry
        protection before this. A crash here previously discarded an entire condor
        job's accumulated truth evaluations for what is, empirically, a transient
        draw. Retrying in-process (not just via a fresh condor job) is sufficient:
        numpy's global RNG is stateful, so a second UltraNest call after a failed
        one draws from already-advanced state, not a repeat.
        """
        import warnings

        attempt = 0
        while True:
            try:
                self.runner.run()
                return self.diagnostics()
            except self._transient_errors as e:
                attempt += 1
                if attempt > self.max_restarts:
                    raise
                warnings.warn(
                    f"GPryEngine.run(): {type(e).__name__}: {e} -- restarting "
                    f"from scratch ({attempt}/{self.max_restarts})."
                )
                self.runner = self._Runner(self._loglike, **self._runner_kwargs)

    def surrogate_logp(self, x) -> np.ndarray:
        """Surrogate log-posterior at (n, d) points (uniform prior: loglike + const)."""
        return np.asarray(self.runner.logp(np.atleast_2d(np.asarray(x, dtype=float))))

    def true_logp(self, x) -> np.ndarray:
        """True log-posterior at (n, d) points -- expensive; used for IS reweighting.

        GPry's ``logp_truth`` is single-point; each point is one full expensive
        likelihood call, so the Python loop is not the bottleneck.
        """
        pts = np.atleast_2d(np.asarray(x, dtype=float))
        return np.asarray([float(self.runner.logp_truth(p)) for p in pts])

    def sample(self, sampler=None, add_options=None) -> SurrogateSamples:
        """MC-sample the surrogate posterior (GPry's nested-sampler interfaces).

        Same transient-UltraNest-failure retry as run() (see its docstring) --
        confirmed directly: a run whose run() converged cleanly (no restart needed)
        still crashed here, in generate_mc_sample(), a separate UltraNest call not
        covered by run()'s own try/except. Unlike run(), a failure here does *not*
        rebuild the Runner: the GP surrogate is already fit and valid, only the
        nested-sampling draw *from* it needs a fresh attempt.
        """
        import warnings

        attempt = 0
        while True:
            try:
                self.runner.generate_mc_sample(sampler=sampler, add_options=add_options)
                break
            except self._transient_errors as e:
                attempt += 1
                if attempt > self.max_restarts:
                    raise
                warnings.warn(
                    f"GPryEngine.sample(): {type(e).__name__}: {e} -- retrying "
                    f"({attempt}/{self.max_restarts})."
                )
        s = self.runner.last_mc_samples()
        x = np.asarray(s["X"])
        w = np.ones(len(x)) if s["w"] is None else np.asarray(s["w"])
        return SurrogateSamples(
            x=x, weights=w, logpost=np.asarray(s["logpost"]), names=self.names
        )

    def diagnostics(self) -> dict:
        return dict(
            n_truth_evals=int(self.runner.surrogate.n_total),
            has_run=bool(self.runner.has_run),
            has_converged=bool(self.runner.has_converged),
        )
