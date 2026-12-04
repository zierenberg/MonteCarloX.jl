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
| `accept!(alg, ΔE)` | linear target, caller tracks nothing | 2.850 ns, 1.003× |
| `accept!(alg, E => E_new)` | any target; caller holds both endpoints | 2.896 ns |
| `accept!(alg, (E = ΔE, M2 = M2 => M2_new))` | several observables | 2.897 ns |

plus `accept_logratio!(alg, logR)` where the caller owns the whole ratio (pseudo-marginal, HMC).
Reading: *how much the energy changed* · *where it was and where it would go* · the same per
named observable. The three are positionally disjoint, so `correction` stays an unambiguous
keyword.

**Two levels, and the delta-vs-pair dispatch lives in only one.** `accept!` is the algorithm's
interface — the caller says what it has. `accept_local!(alg, sys, ΔE)` is the adapter that
*chooses*, asking linearity once and forming the pair from the system's absolute observable.

**Linearity fails by dispatch, not at runtime.** A nonlinear target handed a bare delta must be
a `MethodError` naming itself, via a trait that const-folds — not today's runtime
`assert_linear_ensemble`.

**Per observable, never globally.** A payload field is a *delta* when every log-weight on that
observable is linear and a *pair* otherwise, so one payload freely mixes the two:
`(E = ΔE, M2 = M2 => M2_new)`. Note the subtler case — the *same* observable carrying both a
linear and a nonlinear term forces that field to the pair form.

**No `Ref` form.** An `accept!(alg, x::Ref, Δ)` that commits `x[] += Δ` internally was
considered and dropped: it served only systems with no cheap absolute observable (MCXSpins and
MCXSoftMatter cache `energy(sys)`; Sunny does not), and it hides a mutation the call site
cannot see. The explicit spelling is one token longer and self-evident, and works unchanged for
Wang-Landau:

```julia
if accept!(alg, E[] => E[] + ΔE)
    Sunny.setspin!(sys, prop, site)
    E[] += ΔE
end
```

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
`modification_factor(ens)` / `set_modification_factor!` for WL's `logf` · `ReplicaExchange` stops being `<: AbstractAlgorithm` · `exchange!` (not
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
  `BoltzmannEnsemble` disappear.
- `FunctionLogWeight` wraps a bare callable, auto-applied at the constructor so
  `MetropolisHastingsAlgorithm(rng, logposterior)` keeps working unchanged — the interface
  cannot be defined on `Base.Function` without piracy. There is **no `LogDensity` alias**: two names for one
  type invited reading it as a claim about normalisation, and `FunctionLogWeight(logposterior)`
  says what it is. The wrapper is still load-bearing at the LogDensityProblems boundary, where
  `capabilities` dispatches on the *type* and `dimension` has nowhere else to live.
- Reverts `ddbf817 "refactor API to ensembles"` (2026-03-11), whose message records no
  rationale. `docs/API_DESIGN.md` still documents the old `AbstractLogWeight` names.
- The accessor becomes `logweight(alg)`, with `ensemble` a deprecated alias — landed in
  **step 3a**, not step 1, because it changes the return type rather than just the name.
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
struct FunctionLogWeight{name,F}          <: AbstractLogWeight; f::F; end     # Bayesian branch
# BoxLogWeight{name,T}(lo, hi) — parked to step 7 with microcanonical (§3.5)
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
src/ensembles/      physics.jl          BoltzmannEnsemble, MicrocanonicalEnsemble, GrandCanonicalEnsemble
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

with the delta-vs-pair choice const-folded on `islinear`. Lands at step 5; **still unmeasured**,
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

So the read-back is `coef`, under the same dispatch rule as `accept!`: no name when it is
unambiguous, a name when it is not.

```julia
coef(lw)                  # a single linear log-weight has one slope
coef(composite)           # legal iff the composite spans exactly one coordinate
coef(composite, :E)       # by name otherwise; errors unless every :E term is linear
terms(composite)          # the log-weights themselves — this is what replaced composite[:E]
```

Indexing stays type-disjoint, so no operator carries two meanings:

```julia
binned_lw[2.5]       # BinnedLogWeight by VALUE  -> the weight there (BinnedObject semantics)
composite_lw[:E]     # CompositeLogWeight by NAME -> the term for :E
```

Repeated observables: several log-weights may carry the same name
(`LinearLogWeight(:E,-β) + MulticanonicalLogWeight(:E,bins)` is metadynamics' shape), so
`composite[:Symbol]` is **dropped** — use `terms(composite)`. `coef(composite, :E)` is
well-defined only if every `:E` term is linear (sum the slopes) and must error otherwise.

**`BoxLogWeight` is built** (step 3a, pulled forward so `MicrocanonicalEnsemble` exists):
0 inside `[lo, hi]`, −∞ outside; its delta rule returns the *new-state value* rather than a
difference, because `-Inf - (-Inf) = NaN`, so it is the one type whose delta is not a
difference and it carries `validate(lw, x0)`. On the name: `Uniform` was
rejected (a non-normalised uniform weight is just `Constant` — "uniform" conveys flatness,
which is the part `Constant` already covers, and drops the bound, which is the only
distinguishing feature); `Support` reads as "domain of definition"; `Delta` collides head-on
with `delta_logweight`/`delta_energy`, where delta means *difference* throughout;
`Shell` says the physics twice, since `MicrocanonicalEnsemble` already carries it, and does
not fit the two non-shell consumers (nested sampling's one-sided threshold, and hard
parameter bounds like `coin_flip.jl:108`'s hand-rolled `0 < θ < 1`). The name can still change
if a better one appears while microcanonical is actually used.

Remaining micro-decisions: the composite's type name (`CompositeLogWeight` recommended, so
every concrete type reads `...LogWeight`), and whether "scheme" survives as a docs *category*
now that it is gone from the type names. · `@ensemble` stays parked.

### 3.6 Observable names are optional, defaulting to `:arg`  *(resolved 2026-12-01)*

The name does exactly one job: **route a multi-observable payload to the right log-weight.**
With a single coordinate there is nothing to route, and inside MCX the quantity genuinely is
just "arg" — already the codebase's own word (`logweight(ens, arg)`, `arg_new`, `arg_old`). The
name matters only at the interface with the model. The exception is a physics preset, which
knows its own coordinate: `BoltzmannEnsemble(β)` names `:E`, so a Boltzmann term composes with
a binned term in another coordinate without the user naming anything; an optional leading
Symbol overrides it (`BoltzmannEnsemble(:EJ; β)`). Note the presets become *constructors*, so
the three sites using `BoltzmannEnsemble` as a type migrate: `muca_BlumeCapel.jl:37` and two
assertions in `test_markov_chain_monte_carlo.jl`.

So names **default to `:arg`** and are **required only when a composite spans more than one
coordinate**; two log-weights both defaulting to `:arg` is a construction error naming the
problem. Nearly every example therefore never types a name:

```julia
LinearLogWeight(-β)                                                  # :arg
BinnedLogWeight(bins)                                                # :arg
BoltzmannEnsemble(β)         == LinearLogWeight(:E, -β)              # physics names its coordinate
BoltzmannEnsemble(:EJ; β)    == LinearLogWeight(:EJ, -β)             # ...and lets you override it
LinearLogWeight(:E_pair, -β) + MulticanonicalLogWeight(:M2, bins)    # names required
```

Defaulting to `:E` was **rejected**: it bakes in energy, the same error as §3.8. (It was open
in brainstorm §6.2 and recorded as settled here by mistake.)

### 3.7 `ConstantEnsemble` is deleted  *(resolved 2026-12-01)*

Not merely redundant — **mathematically inert**. `ImportanceWeights` self-normalises
(`weights = exp(logw - log_sum(logw))`), so a constant `c` on the target cancels exactly in
`weights` and `ess`, and only shifts `log_normalization` by `c`. It therefore represents
nothing a user can observe.

Its only real use was as `reweight`'s default target, meaning "no target weight". That becomes
a two-argument method saying what it does:

```julia
reweight(args, source) = ImportanceWeights([-logweight(source, a) for a in args])
```

### 3.7b Ensemble parameters are keyword-only, and the `(rng; β)` constructors are gone  *(resolved 2026-12-02)*

`BoltzmannEnsemble(0.5)` could read as β *or* T, and would silently sample the wrong
distribution. So every preset takes keywords only, each required: `BoltzmannEnsemble(; β)` or
`(; T)` (exactly one), `MicrocanonicalEnsemble(; E, ΔE)`, `GrandCanonicalEnsemble(; β, μ, V)`.
The optional leading Symbol that renames the observable stays positional, since a Symbol
cannot be confused with a parameter value.

And the five `…(rng; β)` algorithm constructors are **retired** per rule 8, rather than merely
gated: `MetropolisAlgorithm`, `GlauberAlgorithm`, `HeatBathAlgorithm`, `Wolff`,
`SwendsenWang`. The target is always written out. 40 call sites migrated, including three
inside `ParallelTempering` itself — which is the argument for the rule: the library was
hiding the target from its own code.

### 3.8 MonteCarloX must not own an energy-shaped hook  *(resolved 2026-12-01: rejected)*

Promoting `energy` to a MonteCarloX generic — so the delta-vs-pair dispatch could move out of
the system packages — is **rejected**. The sampled coordinate is not energy: it is `M2` in
Blume-Capel, `x_end` in the OU example, `logL` in nested sampling, `X` in SmoQy, `θ` in the
Bayesian examples. Promoting `energy` would harden "the coordinate is energy" into the
interface.

The same criticism lands on **`delta_energy`, which MonteCarloX already exports** — the
pre-existing version of the same wart. MCX's own algorithms call it directly and so silently
assume energy: `resample!` (heat bath, `heat_bath.jl:56`) and `NFoldRates`
(`site_events.jl:52`).

So there is exactly one way MCX can own the dispatch, and it is not an energy hook: **ask the
log-weight which observables it needs, then ask the system for them by name.** That is §3.4's
payload builder —

```julia
observables(lw)                               # (:E_pair, :M2)
observable(sys, Val(:M2))                     # absolute, when a term on :M2 is nonlinear
delta_observable(sys, Val(:M2), i, s, δs)     # the delta
```

— which lands in **step 5**, not 3a. Until then `accept_local!` stays in the system packages,
which is the honest place for it: only the system knows what its coordinates are.

Payoff worth naming: once the hooks are keyed by name, `delta_energy` becomes sugar for
`delta_observable(sys, Val(:E), …)`, and heat bath and the n-fold way — which today work *only*
on energy — generalize to any coordinate for free.

Separately and independently: all three sub-packages export a **different** `energy` function
(`MCXSpins.energy !== MCXSoftMatter.energy`), so `using MCXSpins, MCXSoftMatter` already makes
unqualified `energy` ambiguous. That is a real minor defect, but fixing it is not a reason to
put `energy` in MCX's interface, and it can be settled on its own.

### 3.9 The linearity gate: `delta_logweight` dispatches, `assert_linear` unexported  *(resolved 2026-12-02)*

`delta_logweight` turned out to have **zero callers** — exported but dead, since `accept!` used
`logweight(ens, Δ)` for the linear path and an inline subtraction for the pair path. Rather than
delete it, it becomes the gate:

```julia
accept!(alg, Δ::Real)  ->  delta_logweight(logweight(alg), Δ)
```

**defined only for linear log-weights.** A nonlinear target handed a bare delta is now

```
MethodError: no method matching delta_logweight(::BinnedLogWeight{:arg, …}, ::Float64)
```

— dispatch, not a runtime assert, so the check costs nothing and names the offending type.

The **two-argument** `delta_logweight(lw, old, new)` is deleted: five near-identical methods,
no callers, and even `BoxLogWeight` does not need its special case, because `validate`
guarantees the chain starts inside, so `old` is always inside, `logweight(old) == 0`, and the
plain difference is correct. (If `LogFactorial` ever lands, its closed form `-log(new)` is a
real optimization and can reintroduce the method with evidence.)

`assert_linear` stays only as the **construction-time** gate for heat bath, `NFoldRates`,
`Wolff` and `SwendsenWang`, and is **unexported** — those run once, where
`ArgumentError("heat bath needs a linear log-weight…")` beats a `MethodError` from an inner
constructor. Trait dispatch was tried on paper and rejected for exactly that: it would report
`no method matching _accept!(::NotLinear, …)`, which is worse for the reader than the sentence.

### 3.11 `NegInfBoundary` sign — confirmed correct  *(checked 2026-12-02)*

Verified empirically, since a sign error here would silently invert confinement:

```
inside   logweight(lw, 2.5)  =  0.0
outside  logweight(lw, 99.0) = -Inf   ->  w = exp(-Inf) = 0
accept!  inside -> outside: false     (escape rejected)
         inside -> inside : true
```

`-Inf` is the log of **zero weight**, so an out-of-range state is forbidden — which is what
confines a multicanonical or REWL walker to its window. `+Inf` would make every escape
certain. The sign is right.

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
otherwise break when step 3a changes that return type.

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
does not collide with step 5.

*Two things worth keeping.* `translate!` was typed to the **umbrella**, so it would have
accepted a select driver with no `accept!` — retyping closed a latent hole. And
`mcmc_Ising2D.jl` **writes no cache**, so byte-identity does not gate the one example this step
changes; verified instead by driving 2×10⁶ steps through the old hand-rolled loop and the
inherited chain side by side — identical configurations, energy and accept counts.

*Deferred:* `MCXSoftMatter` holds a byte-identical copy of the hook, still private as
`_accept_delta!`. Making it public in both packages would put two same-named generics in
sibling packages (the `delta` trap, brainstorm §6.4). Unifying needs named-observable hooks, not an
energy hook — see §3.8; it lands with the payload builder in step 5.

### Step 3a — one log-weight hierarchy  *(first breaking change)*

`AbstractLogWeight`; `LinearLogWeight`, `BinnedLogWeight`, `FunctionLogWeight`,
`CompositeLogWeight` with `+`, `terms`, `observables`, `coef`; presets
`BoltzmannEnsemble` / `GrandCanonicalEnsemble` in `src/ensembles/`; delete `FunctionEnsemble`
and the `linear=` flag so linearity becomes structural; the §3.2 directory moves. **Reparent
`MulticanonicalEnsemble` / `WangLandauEnsemble` onto `AbstractLogWeight` without touching
their internals.**

**Also the accessor rename here, not in step 1:** `ensemble(alg)` → `logweight(alg)`, with
**no alias** — 0.4 is breaking, so every shim was removed rather than left forwarding
(~90 call sites). Moved out of step 1 because it is not
a rename — it changes what the function *returns*. Six sites depend on getting the **inner**
`BinnedObject` or function today: `lw[arg_vis] -= …` (`flat_histogram.jl:64`),
`set!(logweight(alg), …)` (`parallel_chains_{threads,mpi}.jl`), and
`logweight(alg) === logdensity` (`test_markov_chain_monte_carlo.jl:18`). Doing it in step 1
would mean bolting callable / `getindex` / `setindex!` / `set!` forwarding onto the two types
4b deletes; here it is nearly free: `logweight(lw) === lw` holds for every log-weight, and the adaptive
ones forward `getindex` / `get_values` / `get_centers` to their table, which `table(lw)`
exposes. That last piece was the one real snag — the Wang-Landau accept path indexes the
table directly, and `logweight(alg)` no longer returns it. Step 1's "edit each example once" rationale
does not apply, since 1a already touched those files.

**Why split from 4b:** this half is mechanical and brings everything under one hierarchy. If
the latency gate (G3) trips — the most likely failure in the whole plan, since every distinct
combination is a fresh type — we know it is the type layer and not the adaptive rework.

### Step 3b — adaptive log-weights  *(done 2026-12-02)*

One type, three parts, matching the three things that actually vary across the flat-histogram
family:

```julia
mutable struct AdaptiveLogWeight{name,BO,S,P} <: AbstractLogWeight
    table    :: BinnedLogWeight{name,BO}   # the weights
    stats    :: S                          # what is recorded
    protocol :: P                          # how stats become weights
end
```

The name follows `AdaptiveStep`, which already means "tuned during the run from feedback the
loop produces" — acceptance → step width there, visits → weight table here. Replica exchange is
*not* in this family: it swaps log-weights rather than learning them. Simulated tempering would
be (learned weights over a β index), which is the test that the boundary is in the right place.

**Protocols**, so a method is a swap and not a type: `Multicanonical` (batch, `W -= ln H`, with
Berg's `:recursive` mode), `WangLandau` (per visit, `logf` halved per iteration), **`SAMC`**
(per visit, gain `t₀/max(t₀,tᶻ)` — Liang 2007; new, ~20 lines, no flatness test needed). The
per-visit hook is `onvisit!(protocol, table, x)`, a no-op for batch protocols — which deleted
Wang-Landau's bespoke `accept!` specialization, since the generic `record!` path now does the
decrement.

**Statistics** separated as `VisitHistogram` (counts + cumulative `ever` mask + visited range),
so TMMC's transition matrix and metadynamics' deposited bias are additive later rather than a
second restructure. `merge_statistics!(dst, src)` is the pooling hook; `merge_histograms!`
stays as the collective over it.

Dropped: `record_visits::Bool` (the `records` trait, const-folding). Kept: `warn_overwrite`,
which the LJ-gas example sets. `flatness` stays in `monitoring.jl` taking a `BinnedObject`, so
it works for every protocol including SAMC's convergence check; `smooth!` / `extend!` /
`visited_range` moved to `src/logweights/`.

The physics names are constructors: `MulticanonicalEnsemble`, `WangLandauEnsemble`,
`SAMCEnsemble`. `MulticanonicalAlgorithm` / `WangLandauAlgorithm` **retired** with the
Metropolis family — under this design they say nothing the log-weight does not.

*Verified:* 4 suites pass; 21 examples run; **45/45 caches byte-identical**, which is the real
result — Berg's recursion, `extend!` and `smooth!` were moved verbatim with only field access
retargeted, so the numerics are unchanged by construction.

**What 3b does *not* finish.** Composition now *builds*:
`BoltzmannEnsemble(:E_pair; β) + MulticanonicalEnsemble(:M2, bins)`. But *evaluating* it needs
the named payload, so `muca_BlumeCapel.jl` keeps its `CustomEnsemble` until **step 5** — that
example is step 5's acceptance test, not 3b's.

### 3.12 The linearity gate, and `delta_logweight` deleted  *(resolved 2026-12-02)*

Two rounds on the same question, ending in a deletion.

§3.9 had made `delta_logweight(lw, Δ)` the gate by defining it only for linear log-weights.
That works and costs nothing, but it **does not read** — nothing at

```julia
logR = delta_logweight(logweight(alg), Δarg)
```

says that the linearity requirement is enforced by a *missing method*. So the check moved to
where it is read, naming the type and pointing at the pair form:

```julia
islinear(lw) || throw(ArgumentError("accept!(alg, Δ) needs a linear log-weight, since a " *
    "delta does not determine the change otherwise; got $(typeof(lw)). " *
    "Pass the endpoints: accept!(alg, old => new)."))
```

`islinear` is type-based, so the branch const-folds and the throw is dead code on the linear
path — the same zero cost as the dispatch trick.

**And then `delta_logweight` had nothing left to do.** It was defined only for linear
log-weights, and *linearity is exactly the statement that the weight at a delta is the change it
causes* — so `delta_logweight(lw, Δ) ≡ logweight(lw, Δ)`, verified bit-identical for a linear
weight and for a composite of linear terms, at several Δ. Two definitions, one caller, zero
distinct behaviour: deleted, along with `_sum_delta`, which duplicated `_sum_logweight`.
`accept!` calls `logweight(lw, Δ)` with one line saying why that is the change.

A future `LogFactorial` would want a cheaper rule (`-log(new)` in closed form), but that is the
**pair** form — `delta_logweight(lw, old, new)` — not this one, and it should arrive with a
measurement behind it.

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
otherwise break when step 3a changes that return type.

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
does not collide with step 5.

*Two things worth keeping.* `translate!` was typed to the **umbrella**, so it would have
accepted a select driver with no `accept!` — retyping closed a latent hole. And
`mcmc_Ising2D.jl` **writes no cache**, so byte-identity does not gate the one example this step
changes; verified instead by driving 2×10⁶ steps through the old hand-rolled loop and the
inherited chain side by side — identical configurations, energy and accept counts.

*Deferred:* `MCXSoftMatter` holds a byte-identical copy of the hook, still private as
`_accept_delta!`. Making it public in both packages would put two same-named generics in
sibling packages (the `delta` trap, brainstorm §6.4). Unifying needs named-observable hooks, not an
energy hook — see §3.8; it lands with the payload builder in step 5.

### Step 3a — one log-weight hierarchy  *(first breaking change)*

`AbstractLogWeight`; `LinearLogWeight`, `BinnedLogWeight`, `FunctionLogWeight`,
`CompositeLogWeight` with `+`, `terms`, `observables`, `coef`; presets
`BoltzmannEnsemble` / `GrandCanonicalEnsemble` in `src/ensembles/`; delete `FunctionEnsemble`
and the `linear=` flag so linearity becomes structural; the §3.2 directory moves. **Reparent
`MulticanonicalEnsemble` / `WangLandauEnsemble` onto `AbstractLogWeight` without touching
their internals.**

**Also the accessor rename here, not in step 1:** `ensemble(alg)` → `logweight(alg)`, with
**no alias** — 0.4 is breaking, so every shim was removed rather than left forwarding
(~90 call sites). Moved out of step 1 because it is not
a rename — it changes what the function *returns*. Six sites depend on getting the **inner**
`BinnedObject` or function today: `lw[arg_vis] -= …` (`flat_histogram.jl:64`),
`set!(logweight(alg), …)` (`parallel_chains_{threads,mpi}.jl`), and
`logweight(alg) === logdensity` (`test_markov_chain_monte_carlo.jl:18`). Doing it in step 1
would mean bolting callable / `getindex` / `setindex!` / `set!` forwarding onto the two types
4b deletes; here it is nearly free: `logweight(lw) === lw` holds for every log-weight, and the adaptive
ones forward `getindex` / `get_values` / `get_centers` to their table, which `table(lw)`
exposes. That last piece was the one real snag — the Wang-Landau accept path indexes the
table directly, and `logweight(alg)` no longer returns it. Step 1's "edit each example once" rationale
does not apply, since 1a already touched those files.

**Why split from 4b:** this half is mechanical and brings everything under one hierarchy. If
the latency gate (G3) trips — the most likely failure in the whole plan, since every distinct
combination is a fresh type — we know it is the type layer and not the adaptive rework.

### Step 3b — adaptive log-weights  *(done 2026-12-02)*

One type, three parts, matching the three things that actually vary across the flat-histogram
family:

```julia
mutable struct AdaptiveLogWeight{name,BO,S,P} <: AbstractLogWeight
    table    :: BinnedLogWeight{name,BO}   # the weights
    stats    :: S                          # what is recorded
    protocol :: P                          # how stats become weights
end
```

The name follows `AdaptiveStep`, which already means "tuned during the run from feedback the
loop produces" — acceptance → step width there, visits → weight table here. Replica exchange is
*not* in this family: it swaps log-weights rather than learning them. Simulated tempering would
be (learned weights over a β index), which is the test that the boundary is in the right place.

**Protocols**, so a method is a swap and not a type: `Multicanonical` (batch, `W -= ln H`, with
Berg's `:recursive` mode), `WangLandau` (per visit, `logf` halved per iteration), **`SAMC`**
(per visit, gain `t₀/max(t₀,tᶻ)` — Liang 2007; new, ~20 lines, no flatness test needed). The
per-visit hook is `onvisit!(protocol, table, x)`, a no-op for batch protocols — which deleted
Wang-Landau's bespoke `accept!` specialization, since the generic `record!` path now does the
decrement.

**Statistics** separated as `VisitHistogram` (counts + cumulative `ever` mask + visited range),
so TMMC's transition matrix and metadynamics' deposited bias are additive later rather than a
second restructure. `merge_statistics!(dst, src)` is the pooling hook; `merge_histograms!`
stays as the collective over it.

Dropped: `record_visits::Bool` (the `records` trait, const-folding). Kept: `warn_overwrite`,
which the LJ-gas example sets. `flatness` stays in `monitoring.jl` taking a `BinnedObject`, so
it works for every protocol including SAMC's convergence check; `smooth!` / `extend!` /
`visited_range` moved to `src/logweights/`.

The physics names are constructors: `MulticanonicalEnsemble`, `WangLandauEnsemble`,
`SAMCEnsemble`. `MulticanonicalAlgorithm` / `WangLandauAlgorithm` **retired** with the
Metropolis family — under this design they say nothing the log-weight does not.

*Verified:* 4 suites pass; 21 examples run; **45/45 caches byte-identical**, which is the real
result — Berg's recursion, `extend!` and `smooth!` were moved verbatim with only field access
retargeted, so the numerics are unchanged by construction.

**What 3b does *not* finish.** Composition now *builds*:
`BoltzmannEnsemble(:E_pair; β) + MulticanonicalEnsemble(:M2, bins)`. But *evaluating* it needs
the named payload, so `muca_BlumeCapel.jl` keeps its `CustomEnsemble` until **step 5** — that
example is step 5's acceptance test, not 3b's.

### 3.12 Reopened: the linearity gate should be visible at the accept site  *(raised 2026-12-02)*

§3.9 made `delta_logweight(lw, Δ)` the gate by defining it only for linear log-weights. It
works and costs nothing, but it **does not read**: someone looking at

```julia
logR = delta_logweight(logweight(alg), Δarg)
```

cannot see that the linearity requirement is enforced by a *missing method*. The constraint is
invisible exactly where it matters.

Resolution for **step 4**, which rewrites `accept!` anyway — separate the check from the
computation:

```julia
function accept!(alg, Δ::Real; correction = 0)
    lw = logweight(alg)
    islinear(lw) || throw(ArgumentError(
        "accept!(alg, Δ) needs a linear log-weight (a delta does not determine the " *
        "change otherwise); got $(typeof(lw))"))
    ...
end
```

`islinear` is type-based, so the branch const-folds and the throw is dead code on the linear
path — the same zero cost as the dispatch trick, with the requirement stated where it is read.
`delta_logweight(lw, Δ)` then stays as the *computation* for linear weights and composites of
them, and stops pretending to be a gate.

### Step 4 — the payload inversion  *(done 2026-12-02)*

`accept!(alg, old => new)` replaces `accept!(alg, new, old)`. Written in flow order — where the
chain *is*, then where it would *go* — which reads the same way as `reweight`'s
`source => target`.

**49 arity-3 sites, not the 17 the earlier inventory claimed** — it had missed MCXLatticeMatter
entirely (`pivot`, `double_bridge`, `slither`, `translate`) and several test files. Migrated
with a paren-aware scanner and every diff line read, since the transform *inverts* the argument
order and a wrong one samples the wrong distribution in silence.

Arity 3 is now a loud `ArgumentError` naming the reversal, not a `MethodError` and not a
deprecation:

```
accept!(alg, new, old) is gone. Write accept!(alg, old => new) — note the order is
reversed: the pair reads in flow order, where the chain is => where it would go.
```

**§3.12 applied:** the linearity gate is an explicit `islinear(lw) || throw(…)` at the top of
the `Δ::Real` method, naming the type and pointing at the pair form. `islinear` is type-based,
so the branch const-folds and the throw is dead code on the linear path — same zero cost as the
dispatch trick, with the requirement stated where it is read. `delta_logweight` is back to being
the linear *computation*.

*Verified — and the ungated sites mattered here.* 4 suites pass; 21 gated examples run with
**45/45 caches byte-identical**, which is what proves no order was flipped. Then the six sites
the stream gate cannot see, by hand: `parallel_chains_threads` (needs `-t 4`),
`checkpointing_threads`, `checkpointing`, `parallel_chains_mpi` and `checkpointing_mpi` (2 ranks
under `mpiexec`) all run; `external/sunny/sunny_wl.jl` regenerated from a clean directory and
its DOS compares **column by column** — `MCX bridge`, `MCX native` and `exact` bit-identical,
only Sunny's own column drifted, which is the unpinned `repo-rev = "main"` of §1.1 rather than
anything here.

### Step 5a — the NamedTuple payload  *(done 2026-12-02)*

```julia
accept!(alg, (E_pair = ΔE, M2 = M2 => M2_new))
```

One field per declared observable, and **the field shape is per observable**: a bare delta
where every log-weight on that name is linear, the endpoints `old => new` otherwise. Mixing is
the point. Extra fields are ignored, so one payload can serve several targets; a missing one
errors naming the observable; a positional `Tuple` errors pointing at the named form. Names are
type parameters, so the lookup is a static `getfield` and both the linearity test and the
`records` test resolve from the term's type.

`term(lw, obs)` / `term(alg, obs)` added as the single-term selector, beside `terms`. Not
`logweight(alg, :M2)` — that would read as *evaluate at* `:M2`, colliding with
`logweight(lw, x)`.

*Acceptance test met.* `muca_BlumeCapel.jl` drops its `CustomEnsemble` — a 3-field struct plus
`logweight`, `records`, `record!` and `reset!` methods — for

```julia
lw = BoltzmannEnsemble(:E_pair; T = T) + MulticanonicalEnsemble(:M2, 0:1:length(sys.spins))
```

**110 → 91 code lines**, and the custom `spin_flip!` shrinks to one `accept!` call. 4 suites
pass, 21 examples run, **45/45 caches byte-identical** — which also settles a floating-point
worry: the old code formed the pairwise term's ratio as
`logweight(w, E_new) - logweight(w, E_old)` while the new one uses `logweight(w, ΔE)` directly,
and the accept decisions did not shift.

### 5a.1 The accessor rule, and the cost of getting it wrong  *(revised 2026-12-02)*

**One rule across the whole API: an unnamed accessor is defined only while the target has a
single observable.** Once it spans several, naming it is the only honest spelling — even where
the compiler could guess, because the *reader* cannot.

```julia
histogram(alg)            # single-observable target only
histogram(alg, :M2)       # otherwise
update_logweight!(alg)    # same rule
update_logweight!(alg, :M2; mode = :recursive)
logweight(alg)            # the target
logweight(alg, :M2)       # the log-weight acting on :M2
```

This replaces an earlier version that resolved `histogram(alg)` whenever exactly one *term*
recorded — unambiguous to the compiler but not to a reader of Blume-Capel, where the target has
two observables and only one of them adapts. It also retires `term(lw, obs)`:
`logweight(alg, obs)` is the same thing under the name that was already there. Note the selector
is defined on the **algorithm** only — `logweight(lw, x)` already means *evaluate at x*, so
`logweight(lw, ::Symbol)` would be ambiguous for every log-weight whose coordinate is untyped.

**A performance bug this flushed out.** `_one_observable` tested
`length(unique(observables(lw))) == 1`, and `unique` allocates a `Vector` — on a path that
`logweight(composite, x)` reaches from the hot pair accept. Measured **800 bytes per
`accept!`** on a single-observable composite, which no example happened to exercise.
`observables` is a type parameter, so `allequal` folds to a constant and the throw becomes dead
code. Measured after the fix:

| path | ns | allocs |
|---|---|---|
| linear, delta | **3.46** | 0 |
| linear, pair | 6.29 | 0 |
| composite (1 observable), pair | **6.29** | 0 |
| multicanonical, pair | 13.51 | 0 |
| NamedTuple, 2 observables | **7.88** | 0 |

The composite costs nothing over a single term, which is the proof that the fold happened.
Against brainstorm §6.1's targets — 3.5 ns for the all-linear scalar path, 11.2 ns for the
payload — this is at or better than design. **Any further work on this layer should re-measure
these five rows**: it is the layer every future algorithm goes through, and the `unique` bug
shows a one-line convenience can cost 800 bytes a step without failing a single test.

### Step 5b — system-side observable hooks  *(not started)*

`muca_BlumeCapel` still writes its own `spin_flip!`, because the generic one cannot know that
`:E_pair` and `:M2` live in `sys.interactions[1]` and `[2]`. Closing that needs the §3.4 hooks,
keyed by name per §3.8:

```julia
observable(sys, ::Val{:M2})                  # absolute, for a nonlinear term
delta_observable(sys, ::Val{:M2}, i, s, δs)  # the delta
```

**Open before building it:** who declares the mapping. Two one-liners per observable on the
system is explicit and handles repeats; naming the *interactions* instead
(`obsname(::CrystalField) = :M2`) writes itself but breaks the moment a model carries two
interactions of the same type. 5a already took the large win, so 5b should justify its own
complexity rather than be assumed.

### Step 6 — populations  *(done 2026-12-04)*

`Population`; `reduce_to_root!` / `broadcast_from_root!` with identical semantics across
backends, replacing the `merge!` extension the old portability test contradicted; retire
`ParallelMulticanonical`, `ParallelTempering` and `ParallelChains`.

#### 6.1 A backend counts workers, a population counts members  *(resolved 2026-12-04)*

The first cut baked `nmembers == nworkers` in: `ThreadsBackend` stored a **member** count, and
`Population` asserted the local length against `rank_indices(backend)`. Johannes caught that the
two need not match. Now:

- `size(backend)` is threads or ranks; `ThreadsBackend()` carries no count at all, because under
  shared memory every member is local and threads only schedule the loop.
- `size(pop)` is the member count, derived at construction (an `Allreduce` under MPI).
- `distribute(n, backend)` maps members onto workers — `1:n` under Threads, a balanced
  contiguous block under MPI. `members(pop)` is the range afterwards.

`exchange!` was rewritten for several members per worker: every worker walks **all** pairs in
increasing ladder order and classifies each one — both members local (swap in-process, no
comms), one local (point-to-point), neither (skip) — then one `Allgatherv` rebuilds the global
permutation. Two things that only matter once a rank holds more than one pair: the MPI tag is
the **pair id**, not the stage (the old tag would cross messages), and the ratio needs both
log-weights, so the weight travels even under `move = :states`. Deadlock-free because a rank can
only be past pair *k* once both participants finished it. With one member per rank it degenerates
to the previous code, and the gate confirms byte-identical streams.

#### 6.2 Naming  *(resolved 2026-12-04)*

| was | is | why |
|---|---|---|
| `rank_indices(backend)` | `distribute(n, backend)` | the backend no longer knows `n`; "rank" is not a Threads concept |
| `nmembers(pop)` | `size(pop)` | one word for a count, matching `size(backend)` |
| `rung(pop, i)` | `indices(pop)[i]` | "in principle it is just an index" — plain data beats a concept name |
| `exchange_logweights!` | `exchange!(pop, coord; move)` | `move = :logweights` (default) or `:states`, documented |
| `acceptance_rates` / `acceptance_rate` | `exchange_acceptance` | the `exchange_` prefix keeps it clear of an algorithm's own `acceptance_rate`; the pooled scalar hid the stuck pair |
| — | `exchange_accepted` | the second raw tally, so the global view can reduce before dividing |
| `_group_samples` | `group_samples` | promoted: it is how a ladder measurement comes back |
| `all_members(f, pop)` | `with_parallel(f, pop; combine)` | one way to run over members; asking for a combined answer is a keyword, not a second function |
| — | `gather_to_root` | the missing collective |

#### 6.2b Example naming  *(resolved 2026-12-04)*

Local collections are `alg_list` / `sys_list`, singulars stay `alg` / `sys`. The plain plurals
are **not** available: `algorithms(pop)` and `systems(pop)` are exported accessors, so a local
named `algorithms` shadows one (Johannes caught this). `syss` was rejected on the s-s.

`first(distribute(n, backend))` is gone from the examples. It was never about `distribute` --
which does return the local list, a range of global indices -- but about extracting a scalar for
the single-member `Population(backend, alg, sys)` form. Building the one-element lists instead
makes the Threads and MPI blocks textually identical, which is worth more than avoiding a
length-1 vector. Replica counts come from `size(backend)`, not `Threads.nthreads()`, which is
threads-only.

#### 6.2c `with_parallel(f, pop; combine)`  *(resolved 2026-12-04)*

`all_members` was a second way to iterate members, and its name read like a listing when it was
a boolean reduction -- `members(pop)` is the listing. Johannes: bake it into the
`with_parallel() do ... end` framing. `combine` folds the per-member results and reduces across
workers (`Allreduce` under MPI); without it nothing is collected and nothing is communicated.

It is **one method with `combine=nothing`**, not two: keywords do not dispatch in Julia, so a
second method with the same positional signature is a method-overwriting error at precompile
time. Same lesson as the `label` keyword -- the `nothing` default folds at compile time, so the
plain path is unaffected.

#### 6.3 No accessor communicates  *(resolved 2026-12-04)*

`acceptance_rates`/`acceptance_rate` each ran two `MPI.Reduce` calls, so the natural
`if is_root(pt) … end` around them **deadlocked** — it did, in the MPI test, and had since the
test was written. The invariant now: accessors are local and pure, every collective is a named
`!` verb or `gather_to_root`. The whole class of bug is unwritable, and the global picture is an
explicit `reduce_to_root!` on the raw tallies.

#### 6.4 Ladder measurements are traces, not accumulators  *(resolved 2026-12-04)*

`pt_Ising2D` accumulated `sumE[rung(pt, i)] += energy(sys)` into a full-ladder array on every
rank and hand-wrote `MPI.Reduce`. The number was right, but the shape was a trap, and
`reduce_to_root!` could not even take a plain array. The replacement is what
`optimize_exchange_interval!` and `pt_Ising2D_fullpower_mpi` already did: each member pushes
`(indices(pop)[i], value)` to its own trace, `gather_to_root` collects, `group_samples` groups.
No scattered writes, one idiom on both backends, and the failure mode is loud — a forgotten
gather leaves visibly empty traces where a forgotten sum left a plausible wrong average.

### Step 7 — additive, can slip

`select!` + Suwa–Todo · `BoxLogWeight` + `MicrocanonicalEnsemble` (name still parked, §3.5) ·
`coef`-based cluster bond probability, answering the `cluster.jl:84` `@REVIEW` · REWL's
`windows` / `all_flat` / `merge_windows`, plus a DOS-on-support helper that would delete ~4
lines from each of the two sunny files and fix their disagreement about the support mask ·
`resample!` + population annealing · a **log-weight ladder/schedule** type, the
parameter-indexed family that PT and population annealing both consume (§3.6).

### 6.5 Population measurements — drafted on REWL, not yet built  *(raised 2026-12-04)*

`examples/external/sunny/sunny_rewl.jl` is the reworked draft. It needs three additions, and
nothing else: no `exchange_states!`, no src-side window machinery (an earlier note claiming REWL
needed step 7 was wrong — this REWL moves the WL **tables**, which is `exchange!`'s default).

1. `measure!(m, sys, t; label = k)` plus `labels(m)`. The label is an **integer index**, passed
   as a value at the call site — never a closure over the population, and never β or an energy
   bound, which can be degenerate where an index cannot. Recorded on the same schedule tick as
   the observables, which removes the `length(data(meas, :energies)) > n_before` guard the serial
   `pt_Ising2D` needs today to keep its index trace in lockstep.
   **Optional, and nothing is stored when it is absent** — a serial or multicanonical run must
   not grow a label column it never asked for. Misalignment is caught where the columns meet:
   `group_samples` rejects a label column shorter than its values.

   Settled 2026-12-04, after one wrong turn: a first cut put `nrecorded += 1` and an
   `isempty(labels)` check in the body, which runs **once per Monte Carlo step** at
   `interval = 1` (both `muca_OU` and `muca_sum_gaussian` do this, `muca_OU` twice per step) and
   showed up as ~5% on those two examples. The keyword was not the cause — a keyword with a
   default is a compile-time constant and folds — the per-tick bookkeeping was. Measured after
   the fix: 24.8 ns/call unlabelled, 26.1 ns labelled, so the label costs one `push!`.
   `nrecorded` is gone; the count was recoverable from `length(labels)` anyway, and
   `length(data(m, key))` was never available in general because a histogram-backed measurement
   has no length.

   **Construction and schedules reworked at the same time** (2026-12-04). The only constructor
   now takes a `NamedTuple` of named observables, so a name reads as `E = energy` and cannot
   collide with `interval`/`labeltype` the way a keyword would; a field may be a bare callable
   (target defaults to a time series of reals) or `observable => sink` where the samples go
   somewhere else. The `Dict{Symbol,Measurement}` and vector-of-pairs forms are gone, and with
   them `setindex!`: a `NamedTuple` fixes the set at construction, which is what keeps each
   `Measurement`'s concrete type and makes a tick statically dispatched — measured 24.8 ns and
   ~1 allocation per call before, **3.8 ns and none** after (0 with a histogram sink, asserted
   in `test_measurements.jl`).

   Schedules: `PreallocatedSchedule` → `TimedSchedule`, because it is the *times* that are given
   upfront and the name read as though the storage were preallocated. Storage never is: the
   container protocol is one operation, `push!`, which has to serve a `Vector` (append) and a
   `Histogram` (increment a bin) interchangeably — `muca_OU` uses both at once — so writing by
   tick index is not available. Added `AlwaysSchedule`, which is what a Markov chain actually
   wants: no `interval`, no clock, `measure!(m, sys)` records every call. A time passed to it is
   an `ArgumentError`, not a silently ignored argument. An intermediate attempt to have
   `Measurements` count its own calls was dropped — it added machinery to fake a clock nobody
   wanted, where the real answer was to have no schedule at all (Johannes: "this is just
   sequential recording").

   `interval` **keeps requiring a clock**, and that is deliberate: it is a continuous time
   interval for kinetic Monte Carlo, where an indefinite run cannot enumerate its measurement
   times upfront (Johannes, 2026-12-04). Counting calls internally was considered and rejected
   for that reason. The three cases each ask for what they need — no schedule takes no clock,
   `interval` and `times` take one. Every `interval = 1` was removed, since that was the one
   case asking for a clock to express "every call".

   The label type is a parameter (`labeltype`, default `Int`): an integer indexes
   `group_samples`' vector of groups, any other unique id (a `Symbol`) groups into a `Dict`.
   What must be unique is the source-to-label mapping, not the labels within one `Measurements`
   — they repeat as the source changes, and `indices(pop)` guarantees injectivity because it is
   a permutation. `kwargs...` was removed from the whole `measure!` chain: it was forwarded from
   the plural methods to the singular one and then **discarded** (an observable takes `sys`
   alone), so it was dead plumbing that would have silently swallowed a mistyped `label`.

   **`pt_Ising2D` unified** (2026-12-04): all three blocks now run the same loop —
   `with_parallel` over the members, `Measurements` labelled with `indices(pt)[i]`,
   `group_samples` to regroup by β. The serial block had been iterating replicas by hand, which
   is precisely `with_parallel`'s job (Johannes: "why do we need to iterate over the replicas").
   Two recorded caches changed deliberately: `pt_Ising2D_energies.tsv` in row order only
   (multisets verified identical per replica, 20 000 samples each), and `pt_Ising2D_mpi.tsv`
   because **the MPI block had been running a different protocol** — it never did the
   `ntherm_after_exchange` re-thermalisation the other two do, so the page was comparing
   serial/threads/MPI across different samplers. With that fixed the MPI run on 4 ranks
   reproduces the threads run to the last digit, which is a strong consistency check on
   `exchange!`: one member per rank makes the seeds line up and the shared random number comes
   from the same member's RNG on both backends. Verified by deleting each cache and
   regenerating: serial identical under `-t 1` and `-t 4` (so `with_parallel` is deterministic),
   threads identical, MPI re-recorded.
2. `all_members(f, pop) -> Bool`, the consensus collective: `all` under Threads, `Allreduce(&)`
   under MPI. The WL flatness loop cannot break on local flatness alone.
3. `group_samples(labels, values, n)` — the columnar form, over per-member nested input, so 15
   observables are 15 gathers of plain vectors rather than one vector of 15-tuples.

The shape that falls out: each member accumulates into **its own** container indexed by member,
and records the window/rung index as a label. Nothing is ever written to a slot another worker
also writes, which is what made `sumE[rung(pt,i)] += …` wrong-shaped. Per-rung *binned*
accumulation is the case traces replace: under Threads shared memory makes it easy, under MPI a
rung's histogram would be scattered across ranks (Johannes, 2026-12-04).

Landed while shaping the draft: `split_support(bins, n, overlap)` in `infrastructure/utils.jl`
(windows are slices of the integer spectrum, so `get_windows` + `window_ensemble` and all the
float snapping are gone; named for the `support` it splits, and avoiding a clash of meaning with
`Base.Iterators.partition`, whose argument is a width and whose parts never overlap), and
`support(bo, dim)` on `BinnedObject`, forwarded through the binned log-weights to the algorithm. `merge_windows` was then **deleted entirely**.

#### 6.6 WHAM subsumes window stitching  *(resolved 2026-12-04)*

`wham(histograms, sources)` already evaluated `logweight(sources[j], x)` for arbitrary sources,
so it was never Boltzmann-only. Generalizing it to assemble its counts matrix on the **union** of
the bin centres — rejecting any histogram that is not a contiguous run of the shared grid — makes
it accept windows directly: outside its own window a member's log-weight is `-Inf` and its
histogram has no bin, so it leaves both sums on its own. **No padding by the caller** (Johannes'
call, and it is also the cheaper shape — a window histogram stays window-sized).

That replaced ~50 lines of join-point-and-shift stitching with one call, and is statistically
better: it uses every overlapping bin self-consistently instead of picking one join point by
`argmin(abs.(diff(offset)))`. Verified against a known log-DOS on 2, 3 and 4 overlapping
windows: max error 1.3e-15.

The population-level form is a **method on `wham`**, not a separate name: `wham(pop)` gathers
each member's histogram and log-weight and solves. An earlier `patch_logweights` was dropped —
once WHAM replaced the stitcher, "patch" described an algorithm that no longer existed.

**Bug found on the way** (pre-existing, in `log_sum`): `log_sum(-Inf, -Inf)` evaluated
`exp(-Inf - -Inf) = exp(NaN) = NaN`, which made the vector reduction **order-dependent** —
`[0.0,-Inf,-Inf]` gave `0.0`, `[-Inf,-Inf,0.0]` gave `NaN`. Any bounded-support log-weight
contributes `-Inf` outside its support, so this hit `wham`/`reweight` with `BoxLogWeight` or
`NegInfBoundary`. Fixed with a regression test in `test_utils.jl`.

**Wang-Landau does not get measurements** (Johannes, 2026-12-04). A draft of `sunny_rewl` recorded
labelled observables during the WL loop; that is wrong physics. WL is non-equilibrium while it
runs — `ln f` is still being refined, so the chain has no stationary distribution and a time
average over it estimates nothing. The density of states comes from the converged weight table,
which `wham(pop)` reads. The block was removed, and the example is now purely the DOS.

If per-energy observables ⟨O⟩(E) are ever wanted from WL, they are **binned accumulators keyed by
energy**, filled in a production run at fixed weights — not a time series, and they would have to
travel with the window the way the WL histogram already does by living inside the log-weight.
The labelled-measurement API is demonstrated in `pt_Ising2D` instead, where each rung is genuine
equilibrium sampling at fixed β.

Deferred to its own advanced example: **REWL seeded from parallel tempering**. The clean form is
PT with weight exchange, the timeseries sorted by ladder index afterwards, and the final
configurations stored by index. Doing it with `move = :states` makes member `m` line up with
window `m` for free, but exchanging states is expensive in general, so PT should not be made to
move them (Johannes, 2026-12-04). `sunny_rewl` keeps the Metropolis quench/heat, which is also
what the Sunny reference does and so keeps the comparison honest.

Also found: **Sunny and MCXSpins both export `energy`**, so the bare name is ambiguous in any
file that uses both. `sunny_ising.jl:113`, `sunny_heisenberg.jl:97` and `sunny_pt.jl:115` call it
bare and therefore cannot run; `sunny_rewl` now spells out `MCXSpins.energy`. Invisible so far
because the gate skips `external/sunny/`.

### 6.7 Cluster updates are moves, not algorithms  *(resolved 2026-12-04)*

`Wolff`/`SwendsenWang` were algorithm objects carrying rng + log-weight + buffers while
executing the whole model-specific move — the inverse of `spin_flip!`, where the caller's move
touches the system and the algorithm only decides. Under a hybrid run (which Blume–Capel needs
for ergodicity) that duplicated β across two objects, and `exchange!` would swap only one of
them: silently wrong, no error.

Now `cluster_update!(sys, alg, scheme)` in `MCXSpins/src/updates/cluster_update.jl`. The
algorithm carries rng and target, the scheme carries buffers and statistics
(`cluster_statistics(scheme)`), so one β and one rng drive both move types. The linearity gate
moved from the constructor to the call, where the log-weight now arrives.

Generic for future variants: a scheme implements `build_cluster!` + `flipmask`, and may override
`bond_probability` (Niedermayer) or `involution` (geometric cluster). Measured identity:
`p_bond = 1 - acceptance_probability(MetropolisBalance(), Δ)` to 6e-17, which is why the move is
rejection-free — and why it is Metropolis-specific (Glauber gives 0.731 vs 0.632). Bonds are an
MCXSpins concept; nothing was added to MonteCarloX.

### 6.8 What two production scripts ask for  *(raised 2026-12-04)*

Read against the new API: a parallel-muca KPZ polymer run and a parallel-muca ABP noise sweep.
Both are iterative multicanonical weight learning over a population, written independently.

**Already covered, no new API** (verified):
- `on_root` returns its value — kills ABP's `alg_final = Ref{Any}(); on_root(...) do ... end` dance.
- `Measurements` observables are `f(x)` for whatever `x` you pass, so an **algorithm** works:
  `Measurements((flat = a -> flatness(histogram(a), lo, hi), acc = acceptance_rate))`. That is
  the 8 and 11 parallel `iter_*` history vectors the two scripts keep by hand.
- `with_parallel(pop; combine = +)` replaces `sum(rt.count for rt in rts)` and
  `mean([acceptance_rate(...) for j in 1:n])` — and is correct under MPI, which those are not.

**To build:**

1. **A convergence monitor.** ABP hand-rolls consecutive hits (`stop_hits += 1` / `= 0`, then
   `>= roundtrip_convergence_hits`); the polymer hand-rolls a trailing-window mean
   (`mean(flatness_history[end-4:end]) >= target`). Same idea twice:
   `Converged(target; hits = 3)` / `Converged(target; window = 5)`, fed one scalar per
   iteration, returning whether to stop.

2. **Per-member state in `with_parallel`.** Both keep arrays indexed by chain beside the
   population — `pmuca_sys[i]`, `pmuca_rts[i]`, `chain_fields[i]`, `sweeps[i]`. `i` is a
   **global** index into **local** storage: right under Threads, silently wrong under MPI.
   `with_parallel(pop) do i, sys, alg, state`.

3. **A weighted move mixture.** Both build one by hand — the polymer's `make_sweep` with
   `sample(rng, 1:n, Weights(w))`, ABP's `random_move!(sys, alg, moves, weights)`.

4. **A binned adaptive step** (polymer only, but general): `StepField` is a per-bin δ(H) retuned
   toward a target acceptance, where MCX has only the scalar `AdaptiveStep`. Any muca run
   reaching into a deep tail needs a coordinate-dependent step.

**Considered and rejected** (2026-12-04):
- *Tail extrapolation as a protocol/`tails =` keyword.* Both scripts re-apply `extend!` after
  every `update_logweight!`, which argued for folding it in. Johannes: the explicit
  `extend!(lw, :low; anchor, slope)` **is** the readable part of the loop; automating it hides
  the physics.
- *`refine_logweight!(f, pop)`* wrapping merge → root refine → distribute (five occurrences
  across the two scripts and three examples). Hides more than it helps.
- *A `learn_multicanonical!` driver.* The two scripts differ in exactly the places that matter
  (budget schedule, early-stop rule, retuning, movie capture). Ship pieces, not a driver.

Also exposed: `extend!`, `visited_range` and `smooth!` are **not** in the algorithm accessor
forwarding list (`histogram`, `visited`, `modification_factor`, `table`, `support`), so user code
must write `extend!(logweight(alg), …)` — the `histogram(logweight(alg))` shape already rejected
in §3. They should join the list.

## 5. What the gate does not cover

20 of 37 example scripts are discovered; the rest are `*_mpi.jl` / `*_threads.jl`,
`external/sunny/` and `todos/`. Covered well: linear scalar accepts (`mcmc_Ising2D`,
`pt_Ising2D`, `glauber_nonreciprocal_Ising2D`), nonlinear pair accepts (4 × muca),
`FunctionEnsemble` over vectors (5 × inference), multi-observable NamedTuple
(`muca_BlumeCapel`, the only one in the repo).

**Covered by unit tests only, with no gated example:** Wang–Landau, Wolff /
`cluster_update!`, `NFoldRates`, `RejectionSampling`, every
`BalanceFunction`. That is why the gate runs the test suites first. Step 1 added the missing
WL example (`wl_Ising2D.jl`); MPI replica exchange stays test-only.

## 6. Arity-3 inventory (step 4)

| Where | Sites | In the stream gate? |
|---|---|---|
| `inference/{coin_flip,gaussian,sir,eight_schools,house_price_prediction×2}.jl` | 6 | yes |
| `mcmc/{muca_OU,muca_sum_gaussian}.jl` | 2 | yes |
| `infrastructure/{parallel_chains_threads,parallel_chains_mpi,checkpointing,checkpointing_mpi,checkpointing_threads}.jl` | 5 | **no** |
| `external/sunny/sunny_wl.jl` | 1 | **no** |
| `MCXSpins/.../spin_flip.jl:27`, `MCXSoftMatter/.../translate.jl:18` | 2 | indirectly |
| docstrings teaching `(new, old)`: `step_size.jl`, `abstract_ensemble.jl:73`, `metropolis_hastings.jl:75`, `spin_flip.jl:6`, `translate.jl:10`, `sunny_wl.jl:54` | 6 | no |

`mcmc/muca_BlumeCapel.jl:78` is excluded: it passes a positional *tuple* pair, so it migrates
to the NamedTuple in step 5.
