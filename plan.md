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
`islinear`, `observables` were already exported, and `accept!(alg, ::NamedTuple)` already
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
  under Threads, silently wrong under MPI. `with_parallel(pop) do i, sys, alg, state`.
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
  accessor list (`histogram`, `visited`, `modification_factor`, `table`, `support`), so user code
  must write `extend!(logweight(alg), …)`, the shape already rejected elsewhere.
- **The docs build has never been run.** Every `@docs` entry and `@ref` was checked by symbol
  resolution, but the docs environment is not instantiated.
- `c_ceiling()` times MCX immediately after a 3.8 s C burn — the one row whose halves are not
  measured alike. Time MCX first, or fork the C binary.
- `benchmarks/Sunny/Project.toml` pins Sunny by URL with no `rev`; reproducibility rests entirely
  on the committed Manifest.
- Sunny and MCXSpins both export `energy`, so `sunny_ising.jl:113`, `sunny_heisenberg.jl:97` and
  `sunny_pt.jl` (fixed) call an ambiguous bare name. Invisible because the gate skips that tree.
- `sunny_wl.jl` masks the DOS with the per-iteration histogram while `sunny_rewl.jl` uses
  cumulative `visited`; the WL one drops bins visited in earlier iterations.
