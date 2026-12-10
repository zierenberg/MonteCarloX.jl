# MonteCarloX 0.4 — open work

The 0.4 restructure is landed: log-weights, accept/select algorithms, `Population`,
`Measurements`, cluster schemes, docs. What follows is only what is still open. Resolved
decisions live in the code and in git history; this file is the discussion basis.

## The gate

```bash
julia benchmarks/regression.jl --record    # capture a reference
julia benchmarks/regression.jl             # check  (--quick skips the test suites)
```

Correctness decides the exit code; timings are advisory.

| | What | Immune to machine? |
|---|---|---|
| **tests** | 4 suites | yes |
| **streams** | discovered examples regenerate byte-identical caches | yes |
| **physics** | MCX columns of the 5 `bench_*.tsv` byte-identical | yes |
| **timings** | example total ±3 %, compute-heavy ±5 %, speedup factors ±7 % | **no** |

Timings are not portable: an agent/IDE-spawned shell runs ~1.4–1.5× slow on Apple Silicon
(inherited QoS → efficiency cores). Record and check from the same kind of shell, on an idle
machine — a stray background job shows up as a uniform +60 % across every example.

**Not covered by the gate:** `*_mpi.jl`, `*_threads.jl`, `external/sunny/` and `todos/` are
skipped by discovery, so the eight examples migrated on 2026-12-04 are verified only by having
been run by hand (4-rank MPI / `-t 4`). Wang–Landau, cluster updates, `NFoldRates`,
`RejectionSampling` and the balance functions have unit tests but no gated example.

## TODO

### 1. System-side observable hooks  *(built 2026-12-05/06 — uncommitted, needs review)*

**Settled shape: the move owns the delta rules, MonteCarloX owns nothing about moves.**
`spin_flip!` *is* the move — it already calls `accept!` inside and alone knows what it
perturbs — so the per-observable dispatch lives in its own file and builds the payload the
log-weight declares. MonteCarloX gained **zero** new code for this: `terms`, `obsname`,
`islinear`, `observables` were already exported, and `accept!(sampler, ::NamedTuple)` already
existed.

```julia
# MCXSpins/src/updates/spin_flip.jl
flip_payload(lw, sys, site, s_new, δs) =
    NamedTuple{observables(lw)}(map(t -> flip_entry(t, sys, site, s_new, δs), terms(lw)))
```

**Interactions are named**, auto-named from the type, with two of a kind a loud error telling
you to name them (`SpinSystem(spintype, (E_nn = …, E_nnn = …), N)`). `delta` returns a
NamedTuple with the same names, which makes the lookup a one-liner.

**`delta_energy` is gone at every level** — 11 methods plus its export. What survives, per term:

```julia
delta(t, spins, i, s_new)   # what this term changes   — ds_i * Σ_j s_j
energy(t, δ)                # what it costs            — -J * δ, or -_dot(δ, h)
```

and system-side, three entry points where there were nine:

```julia
delta_interactions(sys, i, s_new)              # NamedTuple, one per term  (was delta_sys)
delta_observable(sys, ::Val{:E},   i, s_new)   # the walk over all terms
delta_observable(sys, ::Val{:arg}, i, s_new)   # one-line alias (MCX's unnamed default)
delta_observable(sys, ::Val{name}, i, s_new)   # lookup: delta(sys.interactions[name], …)
```

MonteCarloX exports `delta_observable` because heat bath and `NFoldRates` are **not** moves:
they are handed a site and must ask "what if it took state *s*?" for every candidate, so there
is no move to ask. It sits in the system interface beside `local_states`, `nsites`, `modify!`,
`partners` — keyed by name rather than hard-coded to energy, which is what lets both now run on
`:M` as well as `:E`.

**`ExternalField` discriminates by type**, `{Uniform}` / `{PerSite}`, not by whether `h` is a
container. A uniform Heisenberg direction is an `SVector`, which previously dispatched to the
per-site path and indexed `h[i]` — silently wrong. Now expressible:
`ExternalField(Uniform(), SVector(0,0,0.3))`, named `:M`.

*Considered and rejected:* an `AbstractMove` type in MonteCarloX with `observable`/
`delta_observable` generics (worked, marginally faster, but taught MCX what a move is for no
gain); `coef(t)` replacing `energy(t, δ)` — **wrong**, because a uniform field's contribution is
`-_dot(δ, h)`, an inner product for XY/Heisenberg, not a scalar coefficient; a self-summing
array type, which would privilege one aggregate (Σσ) over the others (Σσ², Σσᵢσⱼ) and charge
every write including cluster moves and full recomputes.

**Open:**
- `delta_observable` is one generic serving both heat bath and `NFoldRates`. Declaring it
  separately for each may read better — needs discussion, must not block generalization.
- `magnetization(sys)` is O(N) on a `track_magnetization=false` system. Models that measure M
  per sweep should keep the default.

### 2. Ladders vs schedules — naming unsettled

PT and population annealing both consume a parameter-indexed family of log-weights. Today
`set_betas(n, βmin, βmax, mode)` returns a bare `Vector{Float64}` and the caller builds
ensembles from it. Open: whether that becomes a type, what it is called, and whether the same
object serves PT (fixed ladder, members exchange along it) and annealing (one schedule the whole
population walks). Also the principled fix for `sunny_rewl`'s β-ladder-vs-uniform-window coverage
mismatch, currently a loud error.

### 3. Remaining algorithm surface

- `select!` + Suwa–Todo — the select family has `resample!` and `Gillespie`; the general
  weighted-selection primitive is missing.
- `BoxLogWeight` + `MicrocanonicalEnsemble` — both exist; unused and untested by any example.
- `resample!` + population annealing — needs §2 first.
- N-dimensional WHAM — `wham` asserts `length(h.bins) == 1`. Everything else already
  generalizes (`BinnedObject` is N-d, `CompositeLogWeight` sums a linear β·E term with a binned
  term in another observable), so lifting that one assertion is what enables PT in one parameter
  and WL in another.

### 4. From two production scripts  *(parallel-muca KPZ polymer, parallel-muca ABP sweep)*

Both are iterative multicanonical weight learning over a population, written independently.

**Already covered, no new API** (verified 2026-12-04): `on_root` returns its value;
`Measurements` observables are `f(x)` for whatever `x` you pass, so an *algorithm* works and
absorbs the 8–11 parallel `iter_*` history vectors; `with_parallel(pop; combine = +)` replaces
hand-rolled `sum(rt.count for rt in rts)` and mean-acceptance loops — and is correct under MPI,
which those are not.

To build:

- **`Converged(target; hits | window)`** — ABP hand-rolls consecutive hits, the polymer a
  trailing-window mean. Fed one scalar per iteration, returns whether to stop.
- **Per-member state in `with_parallel`** — both keep `pmuca_rts[i]`, `chain_fields[i]`,
  `sweeps[i]` beside the population. `i` is a **global** index into **local** storage: right
  under Threads, silently wrong under MPI. `with_parallel(pop) do i, sys, sampler, state`.
- **A weighted move mixture** — both build one by hand (`sample(rng, 1:n, Weights(w))`).
- **A binned adaptive step** — the polymer's `StepField` is a per-bin δ(H) retuned toward a
  target acceptance; MCX has only the scalar `AdaptiveStep`. Any muca run reaching into a deep
  tail needs a coordinate-dependent step.

**Rejected, with reasons** (so they are not re-proposed):

- *Tail extrapolation as a protocol or `tails =` keyword.* Both scripts re-apply `extend!` after
  every `update_logweight!`, which argued for folding it in. The explicit
  `extend!(lw, :low; anchor, slope)` **is** the readable part of the loop; automating it hides
  the physics.
- *`refine_logweight!(f, pop)`* wrapping merge → root refine → distribute (five occurrences
  across the scripts and examples). Hides more than it helps.
- *A `learn_multicanonical!` driver.* The two scripts differ in exactly the places that matter —
  budget schedule, early-stop rule, retuning, movie capture. Ship pieces, not a driver.

### 5. Population measurements for REWL

`examples/external/sunny/sunny_rewl.jl` is a design draft, not runnable. It needs the columnar
`group_samples` (landed) and nothing else from src — this REWL moves the WL **tables**, which is
`exchange!`'s default.

Deferred to its own advanced example: **REWL seeded from parallel tempering** — PT with weight
exchange, timeseries sorted by ladder index, final configurations stored by index. `move = :states`
would line member `m` up with window `m` for free, but exchanging states is expensive, so PT
should not be made to move them.

### 6. Small, uncontroversial

- Forward `extend!`, `visited_range`, `smooth!` from the algorithm — they are missing from the
  accessor list (`histogram`, `visited`, `gain`, `table`, `support`), so user code
  must write `extend!(logweight(sampler), …)`, the shape already rejected elsewhere.
- ~~**The docs build has never been run.**~~ Done 2026-12-09: `docs/` is instantiated and a
  validation build (real nav minus the Literate-generated pages, `checkdocs = :exports`,
  `warnonly` off) is clean — every `@ref` resolves, every exported symbol has a docstring with
  an `@docs` home, no duplicates. Still unrun: the full build, i.e. the `@example` blocks and
  the Literate/Sunny pipeline.
- `c_ceiling()` times MCX immediately after a 3.8 s C burn — the one row whose halves are not
  measured alike. Time MCX first, or fork the C binary.
- `benchmarks/Sunny/Project.toml` pins Sunny by URL with no `rev`; reproducibility rests entirely
  on the committed Manifest.
- Sunny and MCXSpins both export `energy`, so `sunny_ising.jl:113`, `sunny_heisenberg.jl:97` and
  `sunny_pt.jl` (fixed) call an ambiguous bare name. Invisible because the gate skips that tree.
- `sunny_wl.jl` masks the DOS with the per-iteration histogram while `sunny_rewl.jl` uses
  cumulative `visited`; the WL one drops bins visited in earlier iterations.

### 7. Carried over from `brainstorm.md`  *(that file is deleted; these were its only open items)*

Naming is settled and implemented — the five names, `Population`, the log-weight term layer, the
`accept!` payload, balance split by interface, `*Algorithm` → `*Sampler` (2026-12-09), and
`IndependentSampler` replacing the `AbstractSampling`/`DirectSampling` pair. What outlived it:

- **`slope(lw, :E)` — a missing accessor, not a missing method.** Two methods read a parameter
  *out of* the target rather than evaluating it: the cluster bond probability `1 - exp(-2βJ)` and
  the event-chain collision time. Both need β back out of a linear term, gated on linearity.
  `assert_linear` is only half of it. Blocks Wolff / Swendsen-Wang and event-chain MC.
- **Reparameterizing a target every iteration must not retrigger compilation.** Population
  annealing and nested sampling rewrite the target on a schedule (β step, likelihood threshold).
  Terms capture their parameters by value, so each step must be a cheap rebuild or a mutation
  that preserves the type. Related: the type-preserving `set_parameter!(pop, …)` the population
  layer still lacks.
- **REWL needs `windows` / `all_flat` / `merge_windows`** over a `Population` of windowed
  log-weights. `split_support` and `exchange!`'s table move exist; the convergence and merge
  steps are hand-rolled in `examples/external/sunny/sunny_rewl.jl`, which is a draft, not runnable.
- **Out of scope, on purpose**, so it is not re-proposed: SDE/MD integrators (the meeting point is
  an HMC/Langevin *proposal*, not an integrator), variable population size (DMC branching),
  signed or complex weights, and a Bayesian modelling DSL — borrow `LogDensityProblems` +
  `AbstractMCMC` instead.
- **Not yet written anywhere**: the stress-test cases (§10 there) were never designed, and the
  sketches for Suwa-Todo, cluster updates, HMC/NUTS, population annealing, SMC, nested sampling,
  metadynamics/TMMC and event-chain MC were target-notation drafts, superseded by
  `docs/src/algorithms/catalogue.md`, whose **TODO** entries are the live list.

### 8. From the docs pass  *(2026-12-10 — found while renaming `alg` → `sampler`)*

The naming sweep read every page, so these are what the reading turned up. Fixed in passing:
`build_your_own_system.md` and `checkpointing.md` still called `Metropolis(rng; β)` (removed) and
the three-argument `accept!(sampler, new, old)` (now a deliberate `ArgumentError`). Both pages
are among the nine that carry **unexecuted** code.

- **29 unexecuted ```julia blocks are where API drift hides** — against 57 executed `@example`
  blocks. The stale calls above sat in two of them for weeks because nothing runs them. The
  distribution is: `algorithms/index.md` 9, `infrastructure/checkpointing.md` 5, `index.md` 3,
  `infrastructure/measurements.md` 3, `getting_started/build_your_own_system.md` 3,
  `getting_started/systems.md` 2, `algorithms/markov_chain_monte_carlo.md` 2,
  `algorithms/population_monte_carlo.md` 1, `infrastructure/reweighting.md` 1 — and zero in the
  whole `catalogue/` tree, which is fully executed. **Do:** convert each to `@example` where it
  can run; where it genuinely cannot (MPI, `MySystem(...)` pseudo-code), make that visible so no
  one reads it as working code. A ghost-API scan over all 29 is clean as of today, which is the
  state worth keeping.
- **The type tree mixes two suffixes.** Every leaf and family is a `*Sampler`, but the two
  interior nodes are `AbstractMarkovChainSampler` and `AbstractKineticSampler`. Defensible
  — they name a *class* of method rather than the slot — but it should be a decision, not a
  leftover. Alternative: `AbstractChainSampler` / `AbstractKineticSampler`.
- **`update_logweight!` on a SAMC weight is a silent no-op** (`_update!(::SAMC, …) = nothing`),
  while the same verb on Wang-Landau and `update_gain!` on multicanonical/SAMC now raise an
  `ArgumentError` naming the right verb. The remaining silent path is the inconsistent one.
- **173 exported names**, many of them words a user is likely to have their own version of:
  `init`, `next`, `set!`, `add!`, `data`, `times`, `support`, `terms`, `table`, `coef`, `gain`,
  `size`, `rank`, `records`, `protocol`, `statistics`, `samplers`, `systems`, `indices`. The
  stated principle is a minimal public surface; this wants an audit of export vs
  `MonteCarloX.x`. Note the precedent already set by `MonteCarloX.histogram` /
  `MonteCarloX.visited`, left unexported because of the `Plots` clash — which is itself worth
  revisiting, since every flat-histogram example now reads `MonteCarloX.histogram(...)` in
  teaching code.
- **Companion-package design notes are pre-0.4**: `MCXSoftMatter/new_design/*.md` and
  `MCXLatticeMatter/new_design/*.md` still show `Metropolis(rng; β=1.0)`. Not user-facing, but
  they will mislead the next reader — update or park them the way `docs/parked/` works.
- **Two test files cover one 112-line source file**: `test/test_independent.jl` (6 testsets,
  importance *and* rejection) and `test/test_rejection_sampling.jl` (5 testsets, rejection again,
  plus a hit-or-miss integration case). Now that both modes are one `IndependentSampler`, fold
  them into one file organized by mode.
- **Pages still awaiting the rewrite** that `algorithms/index.md` set the shape for:
  `direct_sampling.md`, `markov_chain_monte_carlo.md`, `logweights.md`,
  `population_monte_carlo.md`, `kinetic_monte_carlo.md`, `event_handlers.md`, and the two
  `getting_started/` pages. The overview and the MCMC page still teach accept/select twice, with
  near-identical Gibbs examples; importance/rejection is taught in three places
  (`algorithms/index.md`, `direct_sampling.md`, `catalogue/independent.md`).

### 9. Export audit  *(proposal in `dev/export_audit.md`, awaiting a decision)*

173 exported names. The count is not the problem — six layers honestly need ~150 — the
**collision-prone generic verbs** are. Proof that this is not hygiene: `update!` is exported for
exactly one method (`update!(::Roundtrips, x)`), and `examples/mcmc/muca_OU.jl:91` plus
`muca_sum_gaussian.jl:68` both define `update!(sys, mcmc)`, so each silently becomes a method of
our round-trip counter's function. It works by luck, and every user writing their own `update!`
hits it.

Proposed: drop 20, add 2 (173 → 155) — three foreign bindings (`coef`, `kldivergence`, `size`,
all StatsBase's or Base's own), eight adaptive-layer internals, three binning types, two numeric
helpers, two exchange extension points, and `update!` / `next`. Plus the `histogram` fix: export
**`visits`** (counts, today the unexported `MonteCarloX.histogram`) and **`visited`** (mask, also
unexported today) — 24 places in examples and docs currently read `MonteCarloX.histogram(...)` in
teaching code. `visits` is free of both the `Plots` and the `StatsBase` clash. A tier 2 takes
eight more, including the **three exported names for one concept**
(`integrated_autocorrelation_time`, `…_times`, `tau_int`).

### 10. Test suite audit  *(proposal in `dev/test_audit.md`)*

The suite reports 429 tests but makes ~1000 assertions: **606 of them go through a
`check(cond, msg)` + `pass &= …` + `return pass` wrapper** inside 97 `test_*` functions, each
collapsed into one `@test f()`. `check` prints its message only when `test_verbose = true`
(`runtests.jl:7`), which is `false` — so a failure reports `Expression: test_something()` /
`Evaluated: false` and nothing else. That scaffolding is also ~700 of the 4080 lines.

Proposed: `pass &= check(X, "msg")` → `@test X`, file by file, biggest first
(`test_multicanonical.jl` 116, `test_binned_objects.jl` 114, `test_kinetic.jl` 85). Mechanical
and self-verifying — the assertion count must rise and nothing may turn red. Six files are
already in that style and are the model.

Also pending here: **`test_rejection_sampling.jl` and `test_independent.jl` cover one 112-line
source file** (`src/samplers/independent.jl`) and both test rejection mode — fold them into one
file organized by mode. Done already: the test files were renamed to mirror the sources
(`markov_chain.jl` / `kinetic.jl` / `independent.jl`).
