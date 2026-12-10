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
  `record!` / `update_logweight!` / `merge_state!`, with `records` as a trait.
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
- `examples/benchtimes.jl`: per-machine wall-clock timing of every example, recorded under
  `benchmarks/timings/` as a reference across API changes.
- `benchmarks/regression.jl`: one entry point for the API-change gate — the four unit suites,
  byte-identity of every regenerated example cache, byte-identity of the spin-benchmark
  physics columns, and advisory timings. `--record` captures the reference under
  `benchmarks/regression/`.
- Accessors replacing direct field access on flat-histogram ensembles:
  `gain` / `set_gain!` / `update_gain!` (exported), and
  `MonteCarloX.histogram` / `MonteCarloX.visited` (defined but **not** exported, since
  `histogram` collides with Plots).

### Changed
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
- `AbstractMarkovChainMonteCarlo` → **`AbstractMarkovChainSampler`** and
  `AbstractKineticMonteCarlo` → **`AbstractKineticSampler`**, so every node of the tree carries
  the same suffix; it is all Monte Carlo either way. Files follow:
  `src/samplers/markov_chain.jl`, `kinetic.jl`, and the matching test files.
- **No boundary verb is a silent no-op any more.** A protocol declares which iteration-boundary
  call it answers to (`MonteCarloX.boundary_verb`) and defines it; generic fallbacks turn the
  other verb into an `ArgumentError` that names the right one. So `update_logweight!` on a
  Wang-Landau weight, `update_gain!` on a multicanonical one, and *both* on a SAMC weight (whose
  gain decays on its own schedule) now explain themselves — `update_logweight!` on SAMC used to
  return `nothing` and do nothing. Both verbs also exist on `AbstractLogWeight`, so calling
  either on a non-adaptive target says `records(lw)` is false instead of raising a `MethodError`.
- **`alg` → `sampler` in every signature, docstring and reference page**, so the code matches
  what the documentation calls it. Examples use the class instead — `mcmc`, `kmc` — or the method
  (`metro`, `gibbs`, `glauber`, `hmc`, `chains` for a ladder) where several samplers appear in
  one script.
- `update_logweight!` on a Wang-Landau log-weight, and `update_gain!` on a multicanonical or SAMC
  one, now raise an `ArgumentError` naming the verb that fits that protocol, instead of failing
  with a bare `MethodError`.
- `accept!(alg, (E = ΔE, M2 = M2 => M2_new))` — a NamedTuple payload over several observables,
  one field per name the target declares, each field a delta or endpoints depending on whether
  that observable's log-weights are linear. Extra fields are ignored; a positional tuple is an
  error.
- Accessors follow one rule: the unnamed form is defined only for a single-observable target,
  otherwise name the observable — `histogram(alg, :M2)`, `update_logweight!(alg, :M2)`,
  `logweight(alg, :M2)`.
- `accept!(alg, new, old)` → **`accept!(alg, old => new)`** — the endpoints are now a `Pair` in
  flow order, matching `reweight`'s `source => target`. The old three-argument form raises an
  `ArgumentError` that names the reversal, since an inverted log-ratio samples the wrong
  distribution silently.
- `accept!(alg, Δ)` states its requirement where it is read: an explicit linearity check that
  names the offending log-weight and points at the pair form.
- Flat-histogram log-weights unified into one `AdaptiveLogWeight{name,BO,S,P}` — a weight
  table, the statistics it records (`VisitHistogram`), and the protocol that turns one into
  the other (`Multicanonical`, `WangLandau`, `SAMC`). `MulticanonicalEnsemble`,
  `WangLandauEnsemble` and `SAMCEnsemble` are constructors over it, and they now carry an
  observable name, so they compose: `BoltzmannEnsemble(:E_pair; β) + MulticanonicalEnsemble(:M2, bins)`.
- `record_visits` is gone (the `records` trait); `merge_statistics!` pools recorded statistics;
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
  (use `assert_linear`), `should_record_visit` (use the `records` trait), `record_visit!`
  (use `record!`), and the deprecated `update!`/`set!` methods on ensembles (use
  `update_logweight!` / `set_logweight!`).
- `ensemble(alg)` — renamed to `logweight(alg)`, with no alias. The struct field is
  `logweight` too, and `logweight(lw) === lw` holds for every log-weight, so
  `logweight(alg)` is both the target object and its own partial application. The tabulated
  weights of an adaptive log-weight are reached with `table(lw)`, and `getindex` /
  `get_values` / `get_centers` forward to it.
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
