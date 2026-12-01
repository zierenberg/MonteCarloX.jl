# MonteCarloX 0.4 — plan

Companion to `brainstorm.md` (concepts and naming). This is the short list: what is
settled, what still needs a decision, and the step order. Everything below is reproducible
from `benchmarks/regression.jl`; the long working notes were discarded on 2026-12-01 in
favour of this.

## 1. The gate

```bash
julia benchmarks/regression.jl --record    # done 2026-12-01, context=vscode
julia benchmarks/regression.jl             # after every step  (--quick skips the 20-min suite)
```

Correctness decides the exit code; timings are advisory.

| | What | Immune to machine? |
|---|---|---|
| **tests** | 4 suites, 596 tests (MonteCarloX 201, MCXSpins 192, MCXSoftMatter 126, MCXLatticeMatter 77) | yes |
| **streams** | 20 discovered examples regenerate byte-identical caches | yes |
| **physics** | MCX columns of the 5 `bench_*.tsv` byte-identical | yes |
| **timings** | example total ±3 %, 4 compute-heavy ±5 %, 13 speedup factors ±7 % | **no** |

Timings are not portable: an agent/IDE-spawned shell runs ~1.4–1.5× slow on pure compute on
Apple Silicon (inherited QoS → efficiency cores). Same C binary, same machine: 7.68 ns/flip
from an interactive shell vs 8.7–11.0 from the agent. Record and check from the same kind of
shell.

Two harness defects found while recording, both open:

- `c_ceiling()` times MCX immediately after a 3.8 s C burn — the one row whose two halves
  are not measured alike. Time MCX first, or fork the C binary.
- `benchmarks/Sunny/Project.toml` pins Sunny at `repo-rev = "main"`. Sunny got ~40 % faster
  between September and now, moving three stored speedups by −34…−39 % with `mcx_ns`
  unchanged. Pin it.

## 2. Settled

**Performance contract.** Terms live in a `Tuple`, never a `Vector`. The per-step branches
that must const-fold: `islinear(ens)`, `iszero(correction)`, payload lookup by observable
name (names are type parameters), `records(t)`. Fold term tuples with the explicit
`Base.tail` recursion already used in `MCXSpins/src/updates/cluster.jl:77`, not
`sum(map(...))`, which stops inlining past ~8 elements. Defend `accept!(alg, ΔE)` at 1.003×
the hand-written Ising kernel.

**Four `accept!` shapes, all kept.**

| Shape | For | Cost |
|---|---|---|
| `accept!(alg, Δ::Real)` | linear ensemble, caller tracks nothing | 2.850 ns, 1.003× |
| `accept!(alg, x::Ref, Δ)` | caller has only a local delta but needs the absolute coordinate | scalar path + one add on accept |
| `accept!(alg, old => new)` | caller already holds both endpoints | 2.896 ns |
| `accept!(alg, nt::NamedTuple)` | several observables | 2.897 ns |

The `Ref` form is what makes an externally-driven kernel (Sunny) writable with
`local_energy_change` as its only energy call: the algorithm forms whatever its terms need,
applies the balance, and commits `x[] += Δ` iff accepted. Linear keeps the scalar fast path,
and Wang–Landau then works with the *same* kernel. Needs a `check_coordinate(sys, x)` drift
guard in tests, never in the loop.

**Arity-3 `accept!(alg, new, old)` dies loudly**, never deprecated: today is *new first*,
`old => new` reads the other way, and an inverted `logR` samples the wrong distribution
silently. 17 live call sites + 6 docstrings (§6).

**Two abstract driver types**, one per primitive, so custom drivers are first-class and the
balance families pair by construction:

```
AbstractMarkovChainMonteCarlo          steps, ensemble, reset!
├── AbstractAcceptAlgorithm          accept!, accept_logratio!, acceptance_rate
└── AbstractSelectAlgorithm         select!
```

`spin_flip!` is currently typed to the *concrete* `MetropolisHastingsAlgorithm`, which is
why `TableMetropolis` in `mcmc_Ising2D.jl` has to duplicate it. Retyping deletes ~8 lines
from that example — the acceptance test. `reset!` moves to the umbrella, dropping
`run_chain!`'s `hasmethod` guard.

**Immutable terms.** `replica_exchange.jl:208` serialises the ensemble into an MPI packet, so
a parameter-carrying term must be `isbits`: exchangeable as a value, no aliasing across
replicas. Reparameterisation is therefore **rebuild**, not mutate — same type, no
recompilation. Learned terms (holding a `BinnedObject`) are the exception, and are why
explicit collectives exist.

**`logweight(ens)` stays exactly as it is.** Returning a callable such that
`logweight(ens)(E) == logweight(ens, E)` is partial application — the same pattern as Base's
`isequal(x)` / `endswith(s)`. Good Julia, no replacement. For muca/WL it returns the
`BinnedObject` itself, so `get_values(logweight(ens))` already covers 20 of the example
field reads with no new name.

**Settled names.** `SelectionAlgorithm` (not `CandidateSelectionAlgorithm`) ·
`modification_factor(ens)` / `set_modification_factor!` for WL's `logf` · `Binned(bins)`
defaults to `:E` · `ReplicaExchange` stops being `<: AbstractAlgorithm` · `exchange!` (not
`update!`) · `ensemble_index` (not `index`) · keep `advance!(f, pop, replicas, n)`, accepting
both callback arities via `applicable` as `on_root` already does · drop the `Base.merge!`
extension for `reduce_to_root!` / `broadcast_from_root!` · `Population` defaults to
**serial** (`ParallelTempering` currently builds one thread per β, so 40 replicas become 40
threads on 8 cores).

**Log-weight is the primary object, and the name is `logweight`, not `logdensity`.**
Decided 2026-12-01. `logdensity` fails the same test that rejected "ensemble" and "target":
brainstorm §5.3 row 3 (nonreciprocal / vision-cone Ising) has no state function, so **no
density exists** — `energy(::VisionConeInteraction)` throws — while a weight on a local ΔE is
still a true description. Terms are factors, not densities (`BoxLogWeight` is a constraint,
`LogFactorial` a combinatorial factor, muca's `W(E)` a learned bias). Ecosystem interop is a
boundary concern already solved in one line by `ext/LogDensityProblemsExt.jl`, and
`LogDensityProblems.logdensity` is itself only defined up to an additive constant, so
normalisation does not separate the names. Consequences:

- `FunctionEnsemble` is deleted: under §3.1 a log-posterior is just the weight object,
  `Term{:θ}(logposterior)`. `_as_ensemble`'s auto-wrapping goes with it.
- The container is **callable** — `(lw::LogWeight)(x) = logweight(lw, x)` — so "the object"
  and "the partial application" are one thing, and the closure-returning methods on
  `BoltzmannEnsemble` / `ConstantEnsemble` disappear.
- `LogDensity(f; dimension)` becomes a boundary *constructor* producing a `Term{:θ}(f)`, so
  Bayesian users keep their vocabulary and the LogDensityProblems bridge attaches there.
- Reverts `ddbf817 "refactor API to ensembles"` (2026-03-11), whose message records no
  rationale. `docs/API_DESIGN.md` still documents the old `AbstractLogWeight` names.
- The accessor becomes `logweight(alg)`, with `ensemble` a deprecated alias — landed in
  **step 4a**, not step 1, because it changes the return type rather than just the name.
  "Ensemble" survives in prose and in `BoltzmannEnsemble` / `GrandCanonicalEnsemble`.

## 3. Design decisions

### 3.1 The log-weight types, and where the histogram lives  *(resolved 2026-12-01)*

The move to ensembles (`ddbf817`) had a real reason, now recovered: **an ensemble is a
log-weight plus the state needed to learn it.** `MulticanonicalEnsemble` has 1 log-weight
field and 8 learning-state fields (`histogram`, `d_logweight`, `log_cumweight`,
`record_visits`, `warn_overwrite`, `smooth_window`, `visited_min/max`); `WangLandauEnsemble`
has 1 and 3 (`histogram`, `logf`, `visited`).

That role stays, but it needs no new noun: **an adaptive weight is a log-weight.** It forwards
the whole interface, it is callable, and `accept!` treats it as one; the only addition is
`records = true`, a trait. So there is no `Term` and no `AbstractScheme` — each kind is its own
explicitly-named type carrying the observable name as a type parameter:

```julia
abstract type AbstractLogWeight end
records(::AbstractLogWeight) = false          # trait, replaces the record_visits::Bool field

struct LinearLogWeight{name,T}            <: AbstractLogWeight; slope::T; end
struct BinnedLogWeight{name,BO}           <: AbstractLogWeight; table::BO; end
struct LogDensity{name,F}                 <: AbstractLogWeight; f::F; end     # Bayesian branch
# BoxLogWeight{name,T}(lo, hi) — parked to step 8 with microcanonical (§3.5)
mutable struct MulticanonicalLogWeight{name,BO} <: AbstractLogWeight
    logweight     :: BinnedLogWeight{name,BO}   # the weight — one field, as before
    histogram     :: BO                         # the learning state — why this type exists
    d_logweight   :: Vector{Float64}
    log_cumweight :: Vector{Float64}
    smooth_window :: Int
    visited_min   :: Float64
    visited_max   :: Float64
end
records(::MulticanonicalLogWeight) = true
```

Every concrete type is callable (`(lw::LinearLogWeight)(x) = lw.slope * x`), so the object and
its partial application are one thing. The adaptive types **forward** the log-weight half
(`logweight`, `delta_logweight`, `islinear`, `obsname`) to their wrapped `BinnedLogWeight` and
add the learning half (`MonteCarloX.histogram`, `record!`, `update_logweight!`, `merge_state!`,
`reset!`). `WangLandauLogWeight` is the same shape with `logf` + `visited`, exposed as
`modification_factor`.

Two of today's fields disappear: `record_visits::Bool` becomes the `records` trait (so it
const-folds instead of branching per step) and `warn_overwrite::Bool` becomes a
construction-time option.

Nothing is lost at the call site — still **one** object to the algorithm:

```julia
alg = MetropolisHastingsAlgorithm(rng, MulticanonicalLogWeight(:E, E_bins))
lw  = LinearLogWeight(:E_pair, -β) + MulticanonicalLogWeight(:M2, 0:1:N)   # Blume–Capel, composed
```

What the split buys over the monolith: composition (that second line replaces
`muca_BlumeCapel`'s 50-line `CustomEnsemble` *and* is faster, since its Boltzmann part
currently evaluates absolutely twice per step); freezing weights for production is extracting
the `BinnedLogWeight` rather than needing a second type; and one `merge_state!` hook replaces
Wang–Landau's bespoke `accept!` and the awkward parallel merge.

Consequence, consistent with §2: adaptive log-weights are mutable and **not `isbits`**, so they
cannot cross MPI as values — which is exactly why REWL needs explicit collectives rather than
relying on exchange.

**`LinearForm` is dropped.** It was merging several linear terms into one dot product. The
measured 11.2 ns was already reached with plain terms in a `Tuple` and no such merge — the
compiler fuses `c1*Δ1 + c2*Δ2` without help. Unjustified until a measurement demands it.

### 3.2 `src/` layout  *(resolved 2026-12-01)*

`src/logweights/` is the central algebra; `src/ensembles/` is the named-target layer, where
both ensembles and log-densities build on it.

```
src/logweights/     abstractions.jl     AbstractLogWeight, the interface, the records trait
                    linear.jl           LinearLogWeight
                    binned.jl           BinnedLogWeight
                    composite.jl        CompositeLogWeight: tuple of terms, +, observables, getindex, coef
                    multicanonical.jl   MulticanonicalLogWeight: table + histogram + d_logweight + ...
                    wang_landau.jl      WangLandauLogWeight: table + histogram + logf + visited
src/ensembles/      presets.jl          Boltzmann, GrandCanonical, Constant
                    logdensity.jl       LogDensity(f; dimension) + the LogDensityProblems bridge target
src/algorithms/     accept.jl           was metropolis_hastings.jl - the accept! family
                    select.jl           was heat_bath.jl - the select! family
                    direct_sampling.jl  was rejection_sampling.jl
                    balance.jl, abstract_algorithm.jl, kinetic_monte_carlo.jl
src/populations/    population.jl       was infrastructure/parallel_chains.jl
                    replica_exchange.jl moved out of algorithms/
```

`BinnedObject` stays in `src/infrastructure/`. `flat_histogram.jl` disappears: its algorithms
were ensemble-building sugar. The rejection/selection split is agreed; `accept.jl` / `select.jl`
are named after the two primitives and the two abstract driver types.
**`rejection.jl` would be a trap** - it reads as `RejectionSampling`, which is *direct*
sampling, not MCMC; hence `direct_sampling.jl` as that family's home.
`MetropolisHastingsAlgorithm`, `MetropolisAlgorithm` and `GlauberAlgorithm` live in `accept.jl`.

Singular vs plural is mixed in the repo already (`ensembles/`, `algorithms/`, `measurements/`
plural; `event_handler/` singular). Keeping `src/ensembles/` as-is avoids a churn-only rename;
`src/logweights/` is singular as "the log-weight layer".

### 3.3 `histogram` — defined, not exported  *(resolved 2026-12-01)*

`histogram` is exported by Plots and called unqualified by 5 examples, so MonteCarloX defines
it but does **not** export it; call sites write `MonteCarloX.histogram(scheme)`. That fits the
existing convention — examples already use `MonteCarloX.`-qualified calls in ~35 places
(`update!`, `record_visit!`, `should_record_visit`, ...). Retires `visit_histogram`,
`occupancy`, `hist`, `visits`.

### 3.4 The update function builds the payload  *(resolved 2026-12-01: option b)*

For a multi-observable log-weight, `spin_flip!` assembles the named payload from
`observables(logweight(alg))` rather than the user writing it in a custom sweep. Needs two
per-observable system hooks generalising the existing `energy`/`delta_energy` pair:

```julia
observable(sys, ::Val{:M2})                  # absolute, for nonlinear terms
delta_observable(sys, ::Val{:M2}, i, s, δs)  # the delta
```

with the delta-vs-pair choice const-folded on `islinear`. Lands at step 6; **still unmeasured**,
so benchmark it against the §2 numbers before committing the hot path to it. Externally-driven
samplers (Sunny, SmoQy) keep passing the payload explicitly — the hook serves MCXSpins-style
systems.

### 3.5 Parameters and indexing — keep it simple  *(resolved 2026-12-01)*

No parameter-name layer: **presets are constructors**, `BoltzmannEnsemble(β)` →
`LinearLogWeight(:E, -β)`, which is brainstorm rule 5. There is no `lw[:beta]` and no
`parameters(lw)`, because nothing needs them:

- `exchange_log_ratio` (`replica_exchange.jl:110`) is **evaluation only** — four
  `logweight(ens, arg)` calls. Replica exchange never reads a parameter.
- Of the three places that do read back, **two want the slope itself** — cluster bond
  probability `p = 1 - exp(2*slope*J)`, event-chain collision times — and only SmoQy's tilt
  negates it (`λ = -coef(lw)`).

So the read-back is `coef(lw)` on a linear log-weight, with **no Symbol needed**: the
observable is already in the type (`LinearLogWeight{:E}`), so one log-weight has one slope.
Only the composite needs a name to pick a term: `coef(composite, :E)`.

Indexing stays type-disjoint, so no operator carries two meanings:

```julia
binned_lw[2.5]       # BinnedLogWeight by VALUE  -> the weight there (BinnedObject semantics)
composite_lw[:E]     # CompositeLogWeight by NAME -> the term for :E
```

Repeated observables: several log-weights may carry the same name
(`LinearLogWeight(:E,-β) + MulticanonicalLogWeight(:E,bins)` is metadynamics' shape), so
`composite[:Symbol]` is **dropped** — use `terms(composite)`. `coef(composite, :E)` is
well-defined only if every `:E` term is linear (sum the slopes) and must error otherwise.

**The box/range type is parked.** Semantics are settled — 0 inside `[lo, hi]`, −∞ outside;
its delta rule returns the *new-state value* rather than a difference, because
`-Inf - (-Inf) = NaN`, so it needs a one-time `validate(lw, x0)` and is the one type whose
delta is not a difference. The name is **`BoxLogWeight`** as a placeholder: `Uniform` was
rejected (a non-normalised uniform weight is just `Constant` — "uniform" conveys flatness,
which is the part `Constant` already covers, and drops the bound, which is the only
distinguishing feature); `Support` reads as "domain of definition"; `Delta` collides head-on
with `delta_logweight`/`delta_energy`, where delta means *difference* throughout;
`Shell` says the physics twice, since `MicrocanonicalEnsemble` already carries it, and does
not fit the two non-shell consumers (nested sampling's one-sided threshold, and hard
parameter bounds like `coin_flip.jl:108`'s hand-rolled `0 < θ < 1`). Nothing before step 8
needs the type, so the name can settle while microcanonical is built.

Remaining micro-decisions: the composite's type name (`CompositeLogWeight` recommended, so
every concrete type reads `...LogWeight`), and whether "scheme" survives as a docs *category*
now that it is gone from the type names. · `@ensemble` stays parked.

## 4. Steps

Re-derived 2026-12-01 from the §2/§3 decisions. Two ordering rules: **every non-breaking
change comes before every breaking one**, and **each example is edited once**, on names that
stay valid afterwards. Each step ends green on `julia benchmarks/regression.jl`.

### Step 1 — accessors, no behaviour change  *(done 2026-12-01)*

**1a** — `MonteCarloX.histogram(ens)` and `MonteCarloX.visited(ens)`, defined but **not
exported** (`histogram` collides with Plots in 5 examples that call it unqualified; `visited`
stays internal so it cannot be confused with `visited_range`). `modification_factor(ens)` /
`set_modification_factor!(ens, v)` exported, since the WL schedule is user-facing and one test
writes the field. All ensemble field reads rewritten — 24 sites across 9 examples (incl. the 5
in `examples/external/sunny/`, which no gate covers) and 5 test files, plus
`flat_histogram.jl` internally. `Multicanonical` / `WangLandau` deprecation bindings deleted,
since they become live type names.

**1b** — `examples/mcmc/wl_Ising2D.jl`, refereed against Beale's exact DOS as `muca_Ising2D`
is, registered in the docs nav, cache committed. Plus the three field reads whose receiver
comes from an accessor (`logweight(alg).values`, `h.values`, `lw.values`), which would
otherwise break when step 4a changes that return type.

**Why first:** every later step moves these fields, so doing it now converts F7 (field access
as the de facto API, breaking silently) into a mechanical refactor whose gate — byte-identity
— is *guaranteed* to pass; if it fails, an accessor is wrong. The WL example lands here so
Wang–Landau is stream-covered for every later step rather than only from 4b on.

*Verified:* 4 suites pass; 43 regenerated caches byte-identical, 0 differing; the new example
byte-reproducible across two runs and monotonic to 1.7 % of the exact DOS.

*One trap found writing the WL example, worth keeping:* `flatness` inspects **occupied bins
only**, so a histogram covering three bins reads as perfectly flat, and a flat histogram with
20 counts per bin is flat by luck rather than convergence. Both an all-reachable-bins check
and a minimum occupancy are needed — `sunny_wl.jl` and `sunny_rewl.jl` each guard this
differently and neither guards occupancy.

### Step 2 — the two driver families  *(done 2026-12-01)*

Named after their primitives: `AbstractAcceptAlgorithm` (`accept!`) and
`AbstractSelectAlgorithm` (`select!` / `resample!`), matching `accept.jl` / `select.jl`.
Rejected `AbstractRejectionAlgorithm` — `RejectionSampling` already exists as a *direct*
sampling method, and the primitive is named for acceptance, not rejection.

`accepted(alg)` added beside `steps(alg)`, so `acceptance_rate` is defined once per family.
`reset!` moved to the umbrella (counters only for select drivers, counters + `accepted` for
accept drivers), retiring `run_chain!`'s `hasmethod` guard. `spin_flip!` / `spin_exchange!`
and `translate!` retyped to the families.

MCXSpins' private `_accept_delta!` became the documented hook `accept_local!`, which is the
single method a custom accept/reject driver overrides. `IsingTableMetropolis` (renamed from
`TableMetropolis`, since it hard-codes ΔE ∈ {−8,−4,0,4,8}) therefore carries **no log-weight
at all** — one line declares that the delta suffices:

```julia
MCXSpins.accept_local!(alg::IsingTableMetropolis, sys, ΔE) = accept!(alg, ΔE)
```

An earlier attempt gave it a `BoltzmannEnsemble(β)` field instead, purely so the
linearity branch had something to ask. Rejected: an algorithm-level `linear_logweight(alg)`
would be a **global** Bool, and §3.1 settled that linearity is **per observable** — a composite
is linear in `:E` and not in `:M2`. The hook override asserts nothing about the weight and so
does not collide with step 6.

*Two things worth keeping.* `translate!` was typed to the **umbrella**, so it would have
accepted a select driver with no `accept!` — retyping closed a latent hole. And
`mcmc_Ising2D.jl` **writes no cache**, so byte-identity does not gate the one example this step
changes; verified instead by driving 2×10⁶ steps through the old hand-rolled loop and the
inherited chain side by side — identical configurations, energy and accept counts.

*Deferred:* `MCXSoftMatter` holds a byte-identical copy of the hook, still private as
`_accept_delta!`. Making it public in both packages would put two same-named generics in
sibling packages (the `delta` trap, brainstorm §6.4). Unifying needs `accept_local!` *and*
`energy` promoted to MonteCarloX generics — `delta_energy` already is one, so the asymmetry is
pre-existing. Open.

### Step 3 — `accept!(alg, x::Ref, Δ)`

Additive; needs only today's `linear_logweight`. Port `examples/external/sunny/`; add
`check_coordinate`.

**Why before the weight layer:** this is the kernel shape every externally-driven example
ends up using, so landing it now means the Sunny files are edited once, not once here and
again at step 4.

### Step 4a — one log-weight hierarchy  *(first breaking change)*

`AbstractLogWeight`; `LinearLogWeight`, `BinnedLogWeight`, `LogDensity`,
`CompositeLogWeight` with `+`, `terms`, `observables`, `coef`; presets
`BoltzmannEnsemble` / `GrandCanonicalEnsemble` in `src/ensembles/`; delete `FunctionEnsemble`
and the `linear=` flag so linearity becomes structural; the §3.2 directory moves. **Reparent
`MulticanonicalEnsemble` / `WangLandauEnsemble` onto `AbstractLogWeight` without touching
their internals.**

**Also the accessor rename here, not in step 1:** `ensemble(alg)` → `logweight(alg)`, with
`ensemble` kept as a deprecated alias (~90 call sites). Moved out of step 1 because it is not
a rename — it changes what the function *returns*. Six sites depend on getting the **inner**
`BinnedObject` or function today: `lw[arg_vis] -= …` (`flat_histogram.jl:64`),
`set!(logweight(alg), …)` (`parallel_chains_{threads,mpi}.jl`), and
`logweight(alg) === logdensity` (`test_markov_chain_monte_carlo.jl:18`). Doing it in step 1
would mean bolting callable / `getindex` / `setindex!` / `set!` forwarding onto the two types
4b deletes; here it is free, because `LinearLogWeight` and friends are callable by design and
`BinnedLogWeight` is indexable by value (§3.5). Step 1's "edit each example once" rationale
does not apply, since 1a already touched those files.

**Why split from 4b:** this half is mechanical and brings everything under one hierarchy. If
the latency gate (G3) trips — the most likely failure in the whole plan, since every distinct
combination is a fresh type — we know it is the type layer and not the adaptive rework.

### Step 4b — adaptive log-weights

`MulticanonicalLogWeight` / `WangLandauLogWeight` wrapping a `BinnedLogWeight`, with the
`records` trait and `record!` / `update_logweight!` / `merge_state!` / `reset!`. Drops
`record_visits::Bool` (becomes the trait, so it const-folds) and `warn_overwrite::Bool`
(becomes a construction option).

**Why separate:** this is what makes log-weights composable, so it is where
`LinearLogWeight(:E_pair, -β) + MulticanonicalLogWeight(:M2, bins)` first works. One gate
failure then points at one cause.

### Step 5 — the payload inversion  *(riskiest; own commit, nothing else in it)*

Add `accept!(alg, p::Pair)` on the pair rule from 4a; migrate all 17 live call sites; delete
arity-3 in the same commit as a loud `MethodError`; fix the 6 docstrings that teach
`(new, old)`; keep `@test_throws MethodError accept!(alg, 1.0, 2.0)`.

**Why here and alone:** it needs 4a's pair rule, and its failure mode is silent — an inverted
`logR` samples the wrong distribution. **6 of the 17 sites are outside byte-identity** (§6),
so those are run by hand before and after. Mixing anything else into this commit makes the
review worthless.

### Step 6 — named observables and the NamedTuple payload

`observables`; `accept!(alg, nt::NamedTuple)` with compile-time name lookup; the §3.4 hooks;
extend the single-observable-implies-the-name rule to `exchange!`. **Per-observable
delta-vs-pair:** several terms may carry the same observable
(`LinearLogWeight(:E,-β) + MulticanonicalLogWeight(:E,bins)` is metadynamics' shape), so the
payload for an observable must be the *pair* if **any** term on it is nonlinear, and
`islinear` is asked per observable, not per term.

**Why after 5:** the NamedTuple is the generalisation of the pair, so one payload convention
changes at a time. *Acceptance test:* `muca_BlumeCapel.jl` loses its `CustomEnsemble` and its
positional-tuple protocol, and gets **faster** — its Boltzmann part stops being evaluated
absolutely twice per step.

### Step 7 — populations

`Population`, serial by default; `reduce_to_root!` / `broadcast_from_root!` with identical
semantics across backends, plus the portability test `test_parallel_ensembles.jl` currently
contradicts; `exchange!`, `ensemble_index`, `advance!`; retire `ParallelMulticanonical` and
`ParallelTempering`.

### Step 8 — additive, can slip

`select!` + Suwa–Todo · `BoxLogWeight` + `MicrocanonicalEnsemble` (name still parked, §3.5) ·
`coef`-based cluster bond probability, answering the `cluster.jl:84` `@REVIEW` · REWL's
`windows` / `all_flat` / `merge_windows`, plus a DOS-on-support helper that would delete ~4
lines from each of the two sunny files and fix their disagreement about the support mask ·
`resample!` + population annealing · a **log-weight ladder/schedule** type, the
parameter-indexed family that PT and population annealing both consume (§3.6).

## 5. What the gate does not cover

20 of 37 example scripts are discovered; the rest are `*_mpi.jl` / `*_threads.jl`,
`external/sunny/` and `todos/`. Covered well: linear scalar accepts (`mcmc_Ising2D`,
`pt_Ising2D`, `glauber_nonreciprocal_Ising2D`), nonlinear pair accepts (4 × muca),
`FunctionEnsemble` over vectors (5 × inference), multi-observable NamedTuple
(`muca_BlumeCapel`, the only one in the repo).

**Covered by unit tests only, with no gated example:** Wang–Landau, Wolff /
`cluster_update!`, `NFoldRates`, `RejectionSampling`, `ConstantEnsemble`, every
`BalanceFunction`. That is why the gate runs the test suites first. Step 7 adds the missing
WL example; MPI replica exchange stays test-only.

## 6. Arity-3 inventory (step 5)

| Where | Sites | In the stream gate? |
|---|---|---|
| `inference/{coin_flip,gaussian,sir,eight_schools,house_price_prediction×2}.jl` | 6 | yes |
| `mcmc/{muca_OU,muca_sum_gaussian}.jl` | 2 | yes |
| `infrastructure/{parallel_chains_threads,parallel_chains_mpi,checkpointing,checkpointing_mpi,checkpointing_threads}.jl` | 5 | **no** |
| `external/sunny/sunny_wl.jl` | 1 | **no** |
| `MCXSpins/.../spin_flip.jl:27`, `MCXSoftMatter/.../translate.jl:18` | 2 | indirectly |
| docstrings teaching `(new, old)`: `step_size.jl`, `abstract_ensemble.jl:73`, `metropolis_hastings.jl:75`, `spin_flip.jl:6`, `translate.jl:10`, `sunny_wl.jl:54` | 6 | no |

`mcmc/muca_BlumeCapel.jl:78` is excluded: it passes a positional *tuple* pair, so it migrates
to the NamedTuple in step 6.
