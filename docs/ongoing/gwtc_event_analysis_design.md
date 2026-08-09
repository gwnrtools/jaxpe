---
layout: default
title: Design — GWTC real-event analysis
nav_order: 4
parent: Ongoing
---

# Design Note: Analyzing publicly available GWTC events

**Status:** design proposed (2026-08); implementation not started.

---

## Motivation

jaxpe's PE pipeline (`generate-injections` → `run-pe` → `process-samples`, driven by
`jaxpe/config.py` and `jaxpe/cli.py`) currently only analyzes software injections: signals
built from drawn or fiducial parameters, added to simulated (zero or Gaussian) noise via
`make_injection`/`make_injections` in `jaxpe/gw/data.py`. Real, publicly released GWTC
events are not part of this loop — the only real-data code that exists today is
`fetch_open_strain()` (single-detector GWOSC download via gwpy) and
`likelihood_from_strain()` (build a likelihood from strain + a Welch-estimated PSD), both
in `jaxpe/gw/data.py`, exercised only by hand in `examples/04_gw150914.py`.

This note designs the capability to run jaxpe's samplers (HMC/MALA/NS/GPry) and
likelihoods (full and extrinsic-marginalized) against real GWTC strain, at the scale of
choosing *sets* of events (not just GW150914 by hand) and fetching their data in
parallel, while leaving the injection pipeline's behavior untouched.

## Guiding constraint

The injection path must not change behavior. New real-event capability is additive — new
modules, new CLI subcommands — except for one deliberate, behavior-preserving refactor
(Stage 0 below) that extracts logic already duplicated in intent so both paths can share
it, which is the "move it out to a common file" the capability explicitly calls for.

## Stage 0 — extract the reusable core out of `cli.py::run_pe()`

`run_pe()` does three logically separable things, currently welded together and coupled
to `injection_params`:

1. **Waveform selection** (`--waveform`/`--domain` → `WaveformModel`) — already
   data-source-agnostic, just needs to move.
2. **Likelihood construction** (`full` / `marginalized_phase_distance` /
   `marginalized_intrinsic` → `log_prob_fn`, `bounds_dict`) — currently reads
   `injection_params[n]` directly in a couple of places (fixed extrinsic values, GPry
   ref-bounds centering). Needs a `reference_params: dict` parameter instead, populated
   from injection truths on the injection path and from GWOSC catalog point-estimates
   (chirp mass, etc.) on the event path.
3. **Sampler dispatch** (`hmc`/`mala`/`ns`/`gpry` → `raw_samples.npz` + diagnostics) —
   already fully data-source-agnostic.

This becomes `jaxpe/drivers/pe_common.py`, following the precedent already set by
`jaxpe/drivers/relative_binning_pe.py` (which documents exactly this kind of extraction
for the BNS/PhenomT benchmark drivers — see its docstring). `cli.run_pe()` calls into it;
behavior for injections is proven unchanged via a regression test comparing
`raw_samples.npz`/`run_config.json` before/after, byte-for-byte, on a fixed seed.

This is the only piece of the plan that touches existing code.

## Stage (a) — build an event list

**`jaxpe/gw/events/catalog.py`** wraps the GWOSC Event Portal
(`gwosc.datasets.query_events`, or the raw `eventapi/jsonfull/<catalog>/` JSON) for
full per-event metadata: masses, mass ratio, network SNR, FAR, distance, GPS time,
observing run, detectors. Normalizes GWOSC's field names into a stable `EventRecord`
dict once at ingestion, so the rest of the codebase never depends on GWOSC's exact JSON
schema. Caches the raw catalog JSON locally (small — KB to a few MB) with a TTL and a
`--refresh-catalog` override, so "give me the 10 loudest" doesn't hit the network on
every call.

**`jaxpe/gw/events/selection.py`** is a declarative selection spec, mirroring the
distribution mini-language already in `jaxpe/config.py` (same design instinct:
reproducible, diffable, not a source-code edit):

- `catalog`: e.g. `GWTC-3-confident`, `GWTC` (cumulative), `GWTC-2.1-confident`, ...
- `filters`: repeatable `"field op value"` expressions, ANDed (e.g.
  `"network_matched_filter_snr > 8"`, `"observing_run == O3a"`)
- `sort_by` + `order`
- `limit`
- explicit `events: [name, ...]` override/union

Presets translate directly to filter+sort+limit combos:

| user request | resolves to |
|---|---|
| "10 loudest" | sort `network_matched_filter_snr` desc, limit 10 |
| "20 highest mass" | sort `total_mass_source` desc, limit 20 |
| "30 most asymmetric q" | sort `mass_ratio` asc (q = m2/m1 ≤ 1), limit 30 |
| "all O3a" | filter `observing_run == O3a`, no limit |
| others worth adding | closest N (distance asc), lowest-FAR N, BBH/BNS/NSBH mass cuts, extreme-χeff N, explicit GPS range |

**CLI**: `jaxpe list-events --loudest 10 --catalog GWTC-3-confident --outfile events.json`
(also `--highest-mass`, `--most-asymmetric-q`, `--observing-run`, generic `--filter`,
`--sort-by`/`--order`). The output `events.json` is the stage-(a)→(b) handoff artifact:
selected event names + their catalog metadata + the resolved spec — the same role
`config.json` plays beside a generated injection set.

## Stage (b) — parallel fetch + PSD cataloging + local cache

**`jaxpe/gw/events/fetch.py`**:

- For each event × detector: resolve the best public strain segment (GWOSC's
  `locate`/`fetch_open_data`, preferring 16 kHz where published, falling back to 4 kHz)
  around GPS trigger time.
- PSD: prefer the *official* analysis PSD from the event's GWTC data release when
  resolvable, otherwise fall back to a Welch estimate from off-source strain — reusing
  `welch_psd()` from `jaxpe/gw/psd.py` unchanged, not duplicated. GWOSC's exact URL
  scheme for per-event official PSDs was not fully pinned down from documentation alone
  (it routes through PESummary metafiles on Zenodo records linked per-event) — this
  needs a short hands-on investigation spike at implementation time. The module should
  make PSD source pluggable (`official`/`welch`/`auto`) and log+record which one was
  actually used per detector, so a fallback is never silent.
- Concurrency: `concurrent.futures.ThreadPoolExecutor` (I/O-bound downloads — threads
  suffice, no need for multiprocessing), `--workers N`, retry-with-backoff, atomic
  download-to-tmp-then-rename (important on ALICE's shared NFS `$HOME`, since concurrent
  HTCondor jobs could otherwise race on a shared cache).
- Local cache layout under (by default) `~/.jaxpe/gwosc_cache/`, overridable via
  `--cache-dir`:
  ```
  catalog/<cat_name>.json
  strain/<EVENT>/<IFO>-<gps_start>-<duration>.hdf5
  psd/<EVENT>/<IFO>-psd.dat
  manifest/<EVENT>.json   # source URLs, checksums, sample_rate, duration, psd_source, fetch_time
  ```
- Idempotent: a manifest entry + verified file already present is skipped, not
  re-downloaded — this is the "maintain a cache of real events locally" requirement.

**CLI**: `jaxpe fetch-events --events-file events.json --cache-dir DIR --workers N
[--psd-source official|welch|auto]`.

## Stage (c) — PE on real events

New subcommand `jaxpe run-event-pe` (deliberately separate from `run-pe --injection`,
not an overload of it, so the injection path's flags/contract stay exactly as they are):

```
jaxpe run-event-pe --event GW150914 --cache-dir DIR \
  --likelihood full|marginalized_intrinsic|marginalized_phase_distance \
  --waveform ... --sampler hmc|mala|ns|gpry --outdir OUT
```

Internally: read the event's manifest → build the likelihood via the existing
`likelihood_from_strain()` (unchanged) using cached strain + cached/estimated PSD → hand
off to the extracted `pe_common` driver from Stage 0 for likelihood-form construction and
sampler dispatch. `full` maps to the existing `NetworkLikelihood.problem()` path;
`marginalized_intrinsic` is exactly the already-implemented extrinsic-marginalized
likelihood (`MarginalizedIntrinsicLikelihood`, marginalizes sky/inclination/phase/
distance/time — already exists and works for injections; it just needs a
real-strain-built `like` instead of an injection-built one, which `pe_common` makes
trivial).

Output keeps the same `raw_samples.npz` + `run_config.json` shape, with
`run_config.json["source"]` distinguishing `{"type": "injection", ...}` from
`{"type": "event", "name": ..., "catalog": ..., "manifest": ...}`. `process_samples`
needs only a small generalization (accept an `event.json` sibling with no "truth"
values — it already tolerates missing truths via `.get(n, None)` for corner-plot
overlays).

## Phased delivery

1. **Refactor only** (Stage 0) — no new capability, verified by regression test against
   current injection output.
2. **Catalog + selection** (Stage a) — `list-events`, no fetching yet, fully testable
   offline against a fixture catalog JSON.
3. **Parallel fetch + cache** (Stage b) — `fetch-events`, one live-network test against
   GW150914 marked `@pytest.mark.network`/skippable offline.
4. **`run-event-pe`** (Stage c) — wired onto the Stage 0 driver.
5. *(Optional, if wanted later)* HTCondor campaign generation for real-event batches,
   mirroring `bin/condor/generate_campaign_dag.py`.

## Open decisions before implementation starts

- Cache directory default + NFS-safe locking strategy on ALICE, vs. a user-supplied
  `--cache-dir` per campaign.
- Whether to add `pesummary` as a new optional dependency for official PSD retrieval, or
  hand-roll the Zenodo/DCC URL resolution to keep `jaxpe[gwdata]` lighter.
- How rich the filter language needs to be (simple presets + `field op value`, vs. a
  fuller boolean-expression parser).
