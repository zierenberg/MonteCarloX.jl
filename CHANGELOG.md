# Changelog

All notable changes to MonteCarloX.jl will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## ongoing

### Planned — API redesign (open work tracked in `plan.md`)
- **Log-weight is the central object**, not "ensemble": `AbstractLogWeight` with
  `LinearLogWeight`, `BinnedLogWeight`, `FunctionLogWeight`, `CompositeLogWeight`, each carrying the
  observable it acts on as a type parameter (`ln w = Σ f_k(O_k)`).
- Ensembles and log-densities build *on* log-weights, as constructors:
  `BoltzmannEnsemble(β) == LinearLogWeight(:E, -β)`, `GrandCanonicalEnsemble(; β, μ, V)`,
  `MicrocanonicalEnsemble(E0, ΔE)`. A bare callable is accepted directly and wrapped.
- Linearity becomes structural instead of a hand-set `linear=true` flag; `FunctionEnsemble`
  is deleted (a log-posterior is just the weight object).
- Flat-histogram weights keep their learning state but are log-weights too:
  `MulticanonicalLogWeight` / `WangLandauLogWeight` wrap a `BinnedLogWeight` and add
  `record!` / `adapt!` / `merge_state!`, with `isadaptive` as a trait.
- Four `accept!` shapes: a `Real` delta, a tracked `Ref` plus delta, an `old => new` pair, or
  a `NamedTuple` over several observables — replacing `accept!(alg, new, old)`, whose removal
  is a hard error rather than a deprecation (the argument order inverts).
- Two abstract driver types, one per primitive: `AbstractAcceptSampler` (`accept!`) and
  `AbstractSelectSampler` (`select!`).
- Convenience constructors that *build* a log-weight are removed
  (`MetropolisSampler(rng; β=…)`): the target is always explicit at the call site.
- `ParallelChains` → `Population` (serial by default); the `Base.merge!` extension replaced by
  direction-named collectives `reduce_to_root!` / `broadcast_from_root!`.
- `ensemble(alg)` → `logweight(alg)`.
- Parked: the box/range log-weight's final name, and `@ensemble` formula syntax.

### Added
- **Error analysis**, in the new `src/analysis/`: `block_samples` cuts a trace into contiguous
  blocks (views, back-aligned so a partial block costs the oldest samples), and the three
  estimators all take that one
  list and answer to one return contract — `(; estimate, stderror) = <any of them>`:
  `blocking` for the mean, `jackknife` and `bootstrap` for anything nonlinear. Each keeps its
  literature name (Flyvbjerg & Petersen; Busing et al.; Efron), so none carries an `_error`
  suffix — the resampling pair return a bias-corrected `estimate` alongside a `naive` one, which
  an `_error` name would misdescribe. `blocking` has no `naive` field (it corrects nothing) and
  takes no `f` (per-block evaluation of a nonlinear statistic carries an O(1/blocksize) bias,
  which is what the jackknife exists to remove). `jackknife` is the delete-`m_j` estimator, so
  unequal block lengths are exact and it collapses onto the textbook delete-1 formula when the
  blocks are equal — one function instead of two, and the only one of the three that accepts the
  unequal blocks `group_samples` produces, which `blocking` rejects rather than silently
  mis-weighting. `bootstrap` adds order statistics (medians, quantiles) and returns its
  `resamples`. The mean also has a closed form that needs no blocks at all —
  `sqrt(2 * tau_int(x)) * sem(x)` with `StatsBase.sem` — which stays documented rather than
  wrapped, and agreeing with `blocking` is the standard check that the block length is long
  enough. New docs page `infrastructure/error_analysis.md`.
- `examples/benchtimes.jl`: per-machine wall-clock timing of every example, recorded under
  `benchmarks/timings/` as a reference across API changes.
- `benchmarks/regression.jl`: one entry point for the API-change gate — the four unit suites,
  byte-identity of every regenerated example cache, byte-identity of the spin-benchmark
  physics columns, and advisory timings. `--record` captures the reference under
  `benchmarks/regression/`.
- Accessors replacing direct field access on flat-histogram ensembles:
  `gain` / `set_gain!` / `adapt!` (exported), and
  `MonteCarloX.histogram` / `MonteCarloX.visited` (defined but **not** exported, since
  `histogram` collides with Plots).

### Changed
- **`obsname` → `observable`, and the unnamed default observable is `:x` (was `:arg`).** The
  singular accessor names the observable *one term* acts on; `observables(lw)` stays the target's
  key set — the field names `accept!` takes — and is always `map(observable, logweight_terms(lw))`,
  which `CompositeLogWeight` keeps in its type so the lookup folds away. Neither is exported, so
  the old name is a hard `UndefVarError`; MCXSpins, which extends it for interactions as well as
  log-weights, renames with it. The default is `:x` because the layer writes its coordinate as `x`
  throughout (`π(x) ∝ exp(lw(x))`), which makes `delta_observable(sys, ::Val{:x}, i, s_new)` read
  as the coordinate adapter it is. Composing an unnamed term with named ones is no longer
  rejected: the default participates like any other name, so
  `BoltzmannEnsemble(:E; β) + MulticanonicalEnsemble(bins)` spans `(:E, :x)` and `accept!` takes
  both fields.
- **Post-hoc statistics split out of `src/measurements/` into `src/analysis/`.** Two different
  things were both called "diagnostics": online monitors carried *during* a run (the sampler
  counters, `Roundtrips`, `flatness`, `exchange_statistics`) and statistics computed *after* it
  from a recorded trace. The latter now live together — `analysis/autocorrelation.jl`
  (`tau_int`), `analysis/convergence.jl` (`ess`, `rhat`), `analysis/errors.jl` — while the
  online monitors stay in `infrastructure/monitoring.jl`. `measurements/measurements.jl` moved
  to `infrastructure/measurements.jl`, where the docs already filed it, and `src/measurements/`
  is gone. No exported name changed. The docs page splits in two along the same line:
  Diagnostics ("should I believe it?") and Error analysis ("how well do I know it?").
- **`*Algorithm` → `*Sampler` throughout.** `AbstractAlgorithm` → `AbstractSampler`,
  `AbstractAcceptAlgorithm`/`AbstractSelectAlgorithm` → `AbstractAcceptSampler`/`AbstractSelectSampler`,
  `MetropolisHastingsAlgorithm`, `MetropolisAlgorithm`, `GlauberAlgorithm`, `GibbsAlgorithm`,
  `HeatBathAlgorithm` → `…Sampler`. A sampler makes the draw or the decision; an *algorithm* is a
  sampler combined with a target, possibly a `Population`, and the caller's moves — a recipe with
  no type, catalogued in the docs. The old names are a hard `UndefVarError`, not a deprecation.
  `Population`'s accessor and field follow: `algorithms(pop)` → `samplers(pop)`. Sources moved
  from `src/algorithms/` to `src/samplers/`.
  `AbstractSampling` is **removed** rather than renamed, and `DirectSampling` becomes
  **`IndependentSampler`**: there was one member and nothing dispatched on the family, so the
  abstract type bought nothing but a "Sampling" node in a tree of "Sampler"s.
  `ImportanceSampling` / `RejectionSampling` keep their names — they select a *mode* of that one
  sampler, they are not samplers of their own. `src/samplers/sample.jl` → `independent.jl`,
  `test/test_sampling.jl` → `test_independent.jl`.
- **The recorded counts are a `StatsBase.Histogram` now, not a function called `histogram`.**
  `Histogram(sampler)` / `Histogram(sampler, :obs)` / `Histogram(lw)` returns the ecosystem's
  type, so `plot(Histogram(sampler))` works through its existing recipe and `.weights` /
  `.edges` read counts and bin edges. It **shares** the counts array, so it stays live while
  sampling continues. This needs no export of ours at all — `Plots` exports `histogram` but not
  `Histogram` — which is why `MonteCarloX.histogram` was unexported in the first place and why
  24 places in examples and docs had to write it out in full.
- **`islinear` joins `StatsAPI.islinear` instead of shadowing it.** StatsAPI owns the name as an
  interface-only function with no methods, StatsBase re-exports it and is already a hard
  dependency, so `import StatsBase: coef, islinear` makes our methods methods of theirs —
  `MonteCarloX.islinear === StatsBase.islinear`. A statistical model can be linear and a
  log-weight can be linear: one question, two argument types. Removes the ambiguity for anyone
  loading both. The same reasoning now covers `rank`, and `bin_edges` settles the last one by
  renaming (both below), so no exported name now resolves to a different binding than another
  package's: `using MonteCarloX` composes with Graphs, StatsBase, Distributions, LinearAlgebra
  and Plots without qualification.
- **`rank` joins `LinearAlgebra.rank` instead of shadowing it.** LinearAlgebra is already a
  hard dependency and `src/infrastructure/parallel_backends.jl` already did `import Base: size`
  so that `size(backend)` is a worker count; declaring `rank` as our own generic next to it was
  inconsistent, and it left the name unbound for anyone writing
  `using MonteCarloX, LinearAlgebra`. A worker index and a matrix rank are disjoint types, so
  one generic carries both: `MonteCarloX.rank === LinearAlgebra.rank`.
- **Accessors follow Julia noun conventions.** `get_centers` / `get_edges` become `centers` /
  `bin_edges`; a 1D object returns one vector, an N-D object returns an N-tuple of per-axis
  vectors, and `centers(x, dim)` / `bin_edges(x, dim)` select one axis. `domain(x)` preserves
  the coordinate representation: a range for regular binning, a vector for arbitrary binning,
  and a tuple of those per axis in N-D. `get_values` becomes `Base.values(x)` so the live
  backing array uses Julia's existing interface. `get_time`
  becomes `Base.time(x)` for `EventQueue` and kinetic samplers, while `set_time!` remains the
  mutating half. `get_domain_elements` is removed in favor of
  `centers(x)[indomain(x)]`; `set_betas` is removed in favor of `range` (or the 1.12+
  `logrange` recipe); and the BinnedObject-only `set!` becomes unexported `set_values!`.
  Examples and tests now use these accessors instead of reading package-owned fields directly.
  `AdaptiveLogWeight.reset!` preserves its cumulative sampled mask while clearing histogram
  counts through `empty!`. The edge accessor is `bin_edges`, not `edges`: a bare `edges`
  collided with `Graphs.edges`, and because Julia resolves a name to a binding *before* it
  dispatches, two separately-owned generics collide at `using` time even though the argument
  types are disjoint.
  Sharing one generic would have meant a Graphs dependency in the core package. `bin_edges` also
  says which edges it means, and it is what every call site already named the result.
  `bin_edges(h::StatsBase.Histogram)` is provided too, under the same 1D/N-D convention:
  StatsBase names this notion `edges` only as a struct field, so there is no generic of theirs
  to extend, and the accessor now reads the same across both.
- **The export surface is simplified.** `record!` replaces the package-owned generic
  `update!(::Roundtrips, ...)`; `tau_int` is the single autocorrelation API for one trace or a
  vector of traces. Binning implementations, adaptive protocols, internal rate/derivative
  helpers, numeric utilities, exchange internals, `next`, and foreign-owned bindings are kept
  module-qualified instead of entering the user's namespace.
- **`visited` → `sampled`, now exported**, and it no longer lags: it was the cumulative mask
  alone, which is only folded in at an iteration boundary, so reading it mid-run answered
  `false` everywhere. It now unions in the current counts, and is still cumulative across
  `reset!`.
- **`visited_range` is removed**, with the `min`/`max` fields it needed and the tracking they
  cost on every recorded visit. It is derivable — `centers(lw)[sampled(lw)]` — and
  nothing but its own test used it. The exact sample extremes it stored were finer than the
  per-bin table they describe, so the bin-resolution answer is the honest one.
- **`support` → `domain`, and `split_support` → `split_domain`.** A correctness fix, not a
  namespace dodge: `domain` returns all bin-coordinate values regardless of weight — a range for
  regular bins, a vector for arbitrary bins, and a tuple of these per axis in N-D. The support is
  the part
  where the target has mass, and that is narrower. The rename happens to clear the last export
  that clashed with another package (`Distributions.support`), which we could not have joined
  anyway: Distributions is a weak dependency and their contract returns a `RealInterval` where
  ours returns the `(lo, hi)` pair that windows are built from.
- **`indomain(logweight)`** — the bins the *target* allows, returned as a mask. A bin at `-Inf`
  carries no weight, so the walker can never be there and no amount of sampling will fill it;
  saying that once in the weight is one declaration the sampler and every diagnostic then honour.
  `indomain` is the mask to index with when reading counts out, since centres and counts must be
  indexed together:
  `plot(centers(logweight(s))[m], Histogram(s).weights[m])`. Not to be confused with
  [`sampled`](@ref): that says where the walker *has been*, this says where it is *allowed*.
- **`flatness` counts empty bins now.** It used to measure only occupied ones, so a histogram
  covering three bins of thirty read as perfectly flat — `wl_Ising2D.jl` carried an
  `all(h[reachable] .> 0)` guard precisely to patch that, with a comment calling it easy to
  forget. An unreached bin is now unflat: `:mean_over_min` gives `Inf` (its minimum is zero) and
  `:max_over_mean` grows with the empty fraction. `Inf`, not `NaN`, when nothing was sampled.
  Which bins are *expected* comes from the weight: forbidden bins (`-Inf`) drop out via
  `indomain`, allowed-but-empty bins count. `flatness(counts::AbstractVector)` is the escape
  hatch for anything the weight cannot express.
  **Three cached outputs move with this.** `muca_BlumeCapel` and `muca_LJgas` log flatness per
  iteration, so their `*_diagnostics.tsv` are regenerated — sampling untouched, the iteration,
  acceptance and round-trip columns byte-identical, only the flatness column changed (BlumeCapel
  iteration 1: 3.91 → 28.2, still falling monotonically). `wl_Ising2D_logweight.tsv` changes in
  exactly two rows, `E = ±(2L² - 4)`, from `0.0` to `-Inf` now that the example declares those
  energies forbidden; every other row and column, and the whole histogram cache, are identical,
  so the trajectory is unchanged.
- **`flatness(lw[, window])`** — an adaptive log-weight knows its expected bins, while the
  sampler exposes only the convenient `Histogram(sampler[, obs])` view. The window is optional
  and takes a range or a pair: `flatness(lw)`, `flatness(lw, -2L^2:0)`.
  `extend!`, `smooth!`, `centers` and `bin_edges` now forward from the sampler too.
- `AbstractMarkovChainMonteCarlo` → **`AbstractMarkovChainSampler`** and
  `AbstractKineticMonteCarlo` → **`AbstractKineticSampler`**, so every node of the tree carries
  the same suffix; it is all Monte Carlo either way. Files follow:
  `src/samplers/markov_chain.jl`, `kinetic.jl`, and the matching test files.
- **No boundary verb is a silent no-op any more.** A protocol declares which iteration-boundary
  call it answers to (`MonteCarloX.boundary_verb`) and defines it; generic fallbacks turn the
  other verb into an `ArgumentError` that names the right one. So `adapt!` on a
  Wang-Landau weight, `adapt!` on a multicanonical one, and *both* on a SAMC weight (whose
  gain decays on its own schedule) now explain themselves — `adapt!` on SAMC used to
  return `nothing` and do nothing. Both verbs also exist on `AbstractLogWeight`, so calling
  either on a non-adaptive target says `isadaptive(lw)` is false instead of raising a `MethodError`.
- **`alg` → `sampler` in every signature, docstring and reference page**, so the code matches
  what the documentation calls it. Examples use the class instead — `mcmc`, `kmc` — or the method
  (`metro`, `gibbs`, `glauber`, `hmc`, `chains` for a ladder) where several samplers appear in
  one script.
- `adapt!` on a Wang-Landau log-weight, and `adapt!` on a multicanonical or SAMC
  one, now raise an `ArgumentError` naming the verb that fits that protocol, instead of failing
  with a bare `MethodError`.
- `accept!(alg, (E = ΔE, M2 = M2 => M2_new))` — a NamedTuple payload over several observables,
  one field per name the target declares, each field a delta or endpoints depending on whether
  that observable's log-weights are linear. Extra fields are ignored; a positional tuple is an
  error.
- Accessors follow one rule: the unnamed form is defined only for a single-observable target,
  otherwise name the observable — `histogram(alg, :M2)`, `adapt!(alg, :M2)`,
  `logweight(alg, :M2)`.
- `accept!(alg, new, old)` → **`accept!(alg, old => new)`** — the endpoints are now a `Pair` in
  flow order, matching `reweight`'s `source => target`. The old three-argument form raises an
  `ArgumentError` that names the reversal, since an inverted log-ratio samples the wrong
  distribution silently.
- `accept!(alg, Δ)` states its requirement where it is read: an explicit linearity check that
  names the offending log-weight and points at the pair form.
- Flat-histogram log-weights unified into one `AdaptiveLogWeight{name,BO,HBO,P}` — a weight
  table, its current visit histogram and cumulative sampled mask, and the protocol that turns
  those counts into weights (`Multicanonical`, `WangLandau`, `SAMC`). `MulticanonicalEnsemble`,
  `WangLandauEnsemble` and `SAMCEnsemble` are constructors over it, and they now carry an
  observable name, so they compose: `BoltzmannEnsemble(:E_pair; β) + MulticanonicalEnsemble(:M2, bins)`.
- `record_visits` is gone (the `isadaptive` trait); `merge_statistics!` pools recorded statistics;
  `smooth!`, `extend!` and `visited_range` moved to the log-weight layer.
- Samplers are classified by how they sample. `IndependentSampler` (independent draws, in
  importance or rejection mode) sits beside `AbstractMarkovChainSampler`, which splits into two
  families named after their primitives: `AbstractAcceptSampler` (`accept!`) and
  `AbstractSelectSampler` (`select!`). `AbstractKineticSampler` nests inside the select
  family — continuous time is the same balance function read as a rate, not a separate class.
  `spin_flip!`, `spin_exchange!` and `translate!` dispatch on the family, so a custom driver
  inherits the hook chain instead of reimplementing it.
- Heat bath's primitive is renamed `resample!` → `select!`, which frees `resample!` for
  population resampling (ancestors + state copy) in population annealing and SMC.
- `accepted(alg)` beside `steps(alg)`; `acceptance_rate` and `reset!` defined once per family.
  `reset!` is universal across drivers, so callers no longer guard with `hasmethod`.
- MCXSpins: `accept_local!(alg, sys, ΔE)` is the documented hook a custom accept/reject driver
  overrides to declare that a local delta suffices.

### Removed
- `validate(lw, x)`, the start-point check. It had no caller anywhere — not in `src/`, the
  tests, the examples or MCXSpins — and for a composite spanning several observables it handed
  the same scalar `x` to every term, so it silently approved a start it never checked (and threw
  a `MethodError` when given the named-tuple coordinate that target actually takes).
  `BoxLogWeight` and `MicrocanonicalEnsemble` now state that the initial state is assumed to lie
  inside the box; the check can come back, routed per observable, once something calls it.
- `MulticanonicalAlgorithm` and `WangLandauAlgorithm` — under the new design they said nothing
  the log-weight does not. Write `MetropolisHastingsSampler(rng, MulticanonicalEnsemble(bins))`.
- Wang-Landau's bespoke `accept!` specialization: the per-visit decrement is the protocol's
  `onvisit!` hook, reached through the generic `record!` path.
- The `(rng; β)` convenience constructors `MetropolisSampler`, `GlauberSampler`,
  `HeatBathSampler`, `Wolff` and `SwendsenWang`. Each silently built a `BoltzmannEnsemble`;
  the target is now always explicit at the call site —
  `MetropolisSampler(rng, BoltzmannEnsemble(β = β))`.
- `delta_logweight` entirely. It was only ever defined for linear log-weights, and linearity is
  exactly the statement that the weight *at* a delta is the change it causes — so it was
  `logweight(lw, Δ)` under another name (verified bit-identical). `accept!` calls `logweight`
  and states the linearity requirement inline.
- `assert_linear` is no longer exported — it remains the construction-time gate for heat bath,
  `NFoldRates`, `Wolff` and `SwendsenWang` only.
- **All deprecation shims** — 0.4 is a breaking release, so old names are gone rather than
  forwarding: `Metropolis`, `Glauber`, `HeatBath`, `MetropolisHastings` (use the `…Algorithm`
  names), `AbstractEnsemble`, `linear_logweight` (use `islinear`), `assert_linear_ensemble`
  (use `assert_linear`), `should_record_visit` (use the `isadaptive` trait), `record_visit!`
  (use `record!`), and the deprecated `update!`/`set!` methods on ensembles (use
  `adapt!` / `set_values!`).
- `ensemble(alg)` — renamed to `logweight(alg)`, with no alias. The struct field is
  `logweight` too, and `logweight(lw) === lw` holds for every log-weight, so
  `logweight(alg)` is both the target object and its own partial application. `getindex`,
  `values` and `centers` forward to binned log-weight values. `BinnedLogWeight(lw)` creates an
  independent fixed snapshot of an adaptive log-weight.
- `FunctionEnsemble`, `ConstantEnsemble`, `BoltzmannEnsemble` as a *type* (now a constructor).

- The deprecated bindings `Multicanonical` and `WangLandau` (aliases of
  `MulticanonicalAlgorithm` / `WangLandauAlgorithm`). They are needed as log-weight type
  names in the redesign, so they are gone one step before being reused rather than silently
  changing meaning.

### TODO
- n-fold kMC convention
- convention clean up (naming)
- comments clean up
- docstring clean up
- documentation clean up

## [0.3.0] - 2026-08-25

### Added
- benchmarks
- inference use cases (still experimental)
- reweighting
- extension to include Distributions.jl
- on-compile checks that could break usage: e.g. if using dx API for Metropolis the logweight has to be linear

### Changed
- documentation incl. real examples that are precomputed
- cleanup in algorithms
- organization of system modules (long-term goal is to have them external)
- organization of algorithms, ensembles, etc
- accept API clear and concise
- restructured event handlers (kMC)

## [0.2.0] - 2026-06-08

### Added
- Parallel tempering algorithm with support for diverse parallelization backends (threads, Distributed, MPI)
- Message-passing backend for parallel algorithms
- Multicanonical sampling with parallelization support
- Advanced multicanonical helpers (weight updates, convergence diagnostics)
- Binning utilities for histogram-based analysis
- `logweight` helper functions for common ensemble compositions
- Comprehensive example gallery: Bayesian inference (coin flip, house price prediction, eight schools), stochastic processes (Poisson, dimerization, Ornstein-Uhlenbeck), large deviation theory, and spin systems
- Literate.jl-based examples that auto-generate documentation and can be run interactively
- Documenter.jl-based documentation with guides and API reference
- Companion package scaffolding for `MCXSoftMatter` (off-lattice particles and bead-spring polymers) and `MCXLatticeMatter` (lattice polymers with translate/slither/pivot/double-bridge moves)

### Changed
- Refactored API around ensemble-based design (Boltzmann, Multicanonical ensembles)
- Reorganized code structure and file naming conventions
- Reorganized and verified tests (unit and some math tests)
- Corrected energy caching along the importance-sampling path
- Tightened argument validation (e.g., error on non-positive step counts)
- Tightened `[compat]` bounds and set `julia = "1.10"` in preparation for registration

## [0.1.0] - Initial release

### Added
- Core Monte Carlo algorithms: Metropolis, heat bath, Gillespie, importance sampling
- Kinetic Monte Carlo
- MCXSpins subpackage (Ising 2D, Blume-Capel models)
- Multicanonical sampling
- Basic measurement utilities
- Binned data structures
