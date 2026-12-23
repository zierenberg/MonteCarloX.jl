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

### 0b. The kinetic path  *(done — see CHANGELOG "the kinetic path, sorted")*

Settled and built. `AbstractKineticSampler` is a third sibling under `AbstractMarkovChainSampler`
(split by primitive: `accept!` / `select!` / `step!`), not a select sampler — an `EventQueue`
selects nothing. The sampler holds the caller's closure (`KineticSampler(rng, sys -> sys.rates)`)
and the `event_source` protocol generic is gone; the dispatch blocker noted here was already
solved by the `::Any` fallback.

The governing invariant for the sources: **a core event source holds numbers, not systems.** That
left four (rate vector, `EventRateTree`, `EventQueue`, `(λ, λ_max)`), moved `SiteEvents`/
`NFoldRates` to MCXSpins, retired `ReactionEvents` into an example, dropped both list handlers
(one redundant, one with an off-by-one that could index past the array), and put the queue on a
heap. Time dependence got its own `step!` method, which thins — the old `Function` source froze
the rate and was silently biased.

Still open in this area, deliberately not built:
- an **indexed queue** (`update!(q, id, t)`, `delete!(q, id)`) for Gibson–Bruck next-reaction and
  for spikes that cancel or reschedule pending events — wants a concrete script first;
- a **hybrid rates + queue source** (background rate plus scheduled events); the two-line
  `min(next_time, first(queue))` recipe is enough until something asks for more.

### 0. Amortize the local conditional in MCXSpins  *(enabled by the index protocol)*

`HeatBathConditional` calls `delta_observable` once per local state, and
`delta(t::PairInteraction, spins, i, s_new)` recomputes `partner_sum` each time — so an Ising
flip walks the neighbourhood twice, Blume-Capel three times, a Potts-like type `q` times. The
physics needs one walk: `Δ_s = (s - s_cur) · Σ_j s_j`, then a multiply per candidate. Measured
now (`select!` alone, allocation-free): 11.5 ns per Ising site, 26.4 ns per Blume-Capel site.

Needs an interaction-level primitive — a per-site partner sum shared across terms — beside the
existing per-candidate `delta`. Only the system can do this, which is why it became possible when
the conditional moved to MCXSpins: MonteCarloX used to ask for each candidate separately. No
MonteCarloX API changes; `benchmarks/regression.jl` and `mcmc_Ising2D.jl` time this path.


### 1. System-side observable hooks  *(built 2026-12-05/06 — uncommitted, needs review)*

**Settled shape: the move owns the delta rules, MonteCarloX owns nothing about moves.**
`spin_flip!` *is* the move — it already calls `accept!` inside and alone knows what it
perturbs — so the per-observable dispatch lives in its own file and builds the payload the
log-weight declares. MonteCarloX gained **zero** new code for this: `terms`, `observable`,
`islinear`, `observables` were already exported, and `accept!(sampler, ::NamedTuple)` already
existed.

```julia
# MCXSpins/src/updates/spin_flip.jl
flip_payload(lw, sys, site, s_new, δs) =
    NamedTuple{observables(lw)}(map(t -> flip_entry(t, sys, site, s_new, δs), logweight_terms(lw)))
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
delta_observable(sys, ::Val{:x},   i, s_new)   # one-line alias (MCX's unnamed default)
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
Recipes build parameter ladders directly with Julia's `range`, or with
`exp.(range(log(hi), log(lo); length=n))` for geometric spacing. Julia 1.12+ callers can use
`logrange(hi, lo; length=n)` for that latter expression, without requiring a package helper or
raising the package's Julia 1.10 compatibility floor. Open: whether a ladder type is needed and
whether the same object serves PT (fixed ladder, members exchange along it) and annealing (one
schedule the whole population walks). Also the principled fix for `sunny_rewl`'s β-ladder-vs-uniform-window coverage
mismatch, currently a loud error.

### 3. Remaining algorithm surface

- `select!` + Suwa–Todo — the general weighted-selection primitive now exists
  (`_weighted_index` behind `select!`); Suwa–Todo itself (rejection-minimizing, non-reversible)
  is still unbuilt.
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
  every `adapt!`, which argued for folding it in. The explicit
  `extend!(lw, :low; anchor, slope)` **is** the readable part of the loop; automating it hides
  the physics.
- *`refine_logweight!(f, pop)`* wrapping merge → root refine → distribute (five occurrences
  across the scripts and examples). Hides more than it helps.
- *A `learn_multicanonical!` driver.* The two scripts differ in exactly the places that matter —
  budget schedule, early-stop rule, retuning, movie capture. Ship pieces, not a driver.

### 5. Population measurements for REWL

`examples/external/sunny/sunny_rewl.jl` assembles REWL from `Population`, windowed adaptive
log-weights, `exchange!` and `wham`. It uses `move=:systems` to match Sunny's reference; the
`move=:logweights` alternative remains available when configurations are larger or otherwise
more expensive to exchange.

Deferred to its own advanced example: **REWL seeded from parallel tempering** — PT with weight
exchange, timeseries sorted by ladder index, final configurations stored by index. `move = :systems`
would line member `m` up with window `m` for free, but exchanging states is expensive, so PT
should not be made to move them.

### 6. Small, uncontroversial

- Forward `extend!`, `visited_range`, `smooth!` from the algorithm — they are missing from the
  accessor list (`histogram`, `visited`, `gain`, `table`, `support`), so user code
  must write `extend!(logweight(sampler), …)`, the shape already rejected elsewhere.
- ~~**The docs build has never been run.**~~ `DOCS_STRICT=true DOCS_DRAFT=true
  DOCS_SKIP_GENERATED=true julia --project=docs docs/make.jl` is the structural check, clean as
  of 2026-12-22. Done 2026-12-09: `docs/` is instantiated and a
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
- **REWL convenience policy is still recipe-level by design.** `split_domain`, explicit
  `move=:systems|:logweights`, population-wide flatness via `with_parallel(combine=...)`, and
  `wham(pop)` are general primitives. A named `REWL` driver would only hide the window, exchange,
  stopping and merge choices that differ between calculations.
- **Out of scope, on purpose**, so it is not re-proposed: SDE/MD integrators (the meeting point is
  an HMC/Langevin *proposal*, not an integrator), variable population size (DMC branching),
  signed or complex weights, and a Bayesian modelling DSL — borrow `LogDensityProblems` +
  `AbstractMCMC` instead.
- **Not yet written anywhere**: the stress-test cases (§10 there) were never designed, and the
  sketches for Suwa-Todo, cluster updates, HMC/NUTS, population annealing, SMC, nested sampling,
  metadynamics/TMMC and event-chain MC were target-notation drafts, superseded by
  `docs/src/algorithms/catalogue.md`, whose **TODO** entries are the live list.

### 7a. AbstractSystem boundary and sparse domains *(open design review)*

The current `AbstractSystem` interface mixes universally useful concepts with an optional
site-based model protocol. `init!`, perhaps a state container contract, and move/model-owned
operations are general; `nsites`, `local_state(s)`, `local_alternatives`, `partners`, and
`delta_observable` specifically describe discrete indexed systems and power the site/rate-event
infrastructure. Open question: split the core system interface from an optional site-system
protocol, or keep these as capability methods used only by samplers that require them.

Related binning question: distinguish storage coordinates from target availability.
`domain(BinnedObject)` is the represented coordinate grid (range/vector per axis). `centers`
provides the aligned coordinates, while `indomain` is currently the mask of finite tabulated
log-weight values. For the Ising spectrum, retain the regular grid and mark absent energies
`-Inf`; this preserves O(1) indexing. A genuinely irregular sparse discrete domain would require
an explicit discrete binning type, not reinterpretation as continuous bins. The name `indomain`
may later become `allowed` because function log-weights cannot define this mask without external
coordinates.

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
- **`adapt!` on a SAMC weight is a silent no-op** (`_update!(::SAMC, …) = nothing`),
  while the same verb on Wang-Landau and `adapt!` on multicanonical/SAMC now raise an
  `ArgumentError` naming the right verb. The remaining silent path is the inconsistent one.
- **173 exported names**, many of them words a user is likely to have their own version of:
  `init`, `next`, `set!`, `add!`, `data`, `times`, `support`, `terms`, `table`, `coef`, `gain`,
  `size`, `rank`, `isadaptive`, `protocol`, `statistics`, `samplers`, `systems`, `indices`. The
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

**Resolved while implementing the histogram fix:** two exports clashed with other packages'
bindings. `islinear` is **fixed** — StatsAPI owns it (interface-only, zero methods), StatsBase
re-exports it and is already a hard dependency, so our methods now join their function:
`MonteCarloX.islinear === StatsBase.islinear`. A model can be linear and a log-weight can be
linear; one question, two argument types.

`support` cannot be joined the same way: Distributions owns it, Distributions is a *weak*
dependency, and their contract returns a `RealInterval` where ours returns the `(lo, hi)` tuple
`_window` and `split_domain` consume. It is nevertheless the right word — the support is where
the target has mass, exactly their meaning — so the proposal is to **unexport** it and keep
`MonteCarloX.support`, as with `histogram`. Cost: one line, `sunny_rewl.jl:102` being the only
caller left now that adaptive flatness operates directly on its selected log-weight. It is then
the last clashing export.

Export cleanup is implemented: foreign-owned bindings, adaptive-layer internals, binning
implementation types, numeric helpers, exchange extension points, `update!`, and `next` are no
longer exported. The `histogram` part is also done: `Histogram(sampler)`,
`sampled(lw)`, `flatness(lw[, min:max])`, with `Histogram(sampler[, obs])` as the sampler
convenience. A tier 2 takes
`tau_int` for one trace or a vector of traces.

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
