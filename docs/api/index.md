---
title: API Reference
layout: default
nav_order: 4
has_children: true
---

# API Reference

This section provides the API documentation for the various components of `jaxpe`.

- [core]({{ site.baseurl }}/docs/api/core.html): Priors, unconstraining transforms, and the `InferenceProblem` interface.
- [gw]({{ site.baseurl }}/docs/api/gw.html): Detectors, PSDs, data handling, FD likelihood, and GW priors.
- [kernels]({{ site.baseurl }}/docs/api/kernels.html): Local MCMC kernels + step-size/mass adaptation.
- [sampler]({{ site.baseurl }}/docs/api/sampler.html): The global-local orchestration loop.
- [flows]({{ site.baseurl }}/docs/api/flows.html): Normalizing-flow wrapper and trainer.
- [diagnostics]({{ site.baseurl }}/docs/api/diagnostics.html): R-hat, ESS, corner/trace plots.
- [surrogate]({{ site.baseurl }}/docs/api/surrogate.html): Active-learning GP surrogates for expensive, non-differentiable likelihoods.
- [config]({{ site.baseurl }}/docs/api/config.html): The declarative run configuration — prior and injection distributions, conditioning, budgets, seeds.
- [drivers]({{ site.baseurl }}/docs/api/drivers.html): The shared end-to-end PE schedule behind the `bin/` relative-binning benchmarks — MAP+Laplace init, warmup/equilibration/production, convergence gating.
