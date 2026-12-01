# MonteCarloX 0.4 — implementation plan

Companion to `brainstorm.md` (concepts and naming, settled 2026-11-30). That document says
*what* the API should be; this one says *how to build it without losing speed*, what the
code in `src/` already tells us that the brainstorm did not look at, and which of the §12
open questions I would close and how.

Written 2026-11-30 against `api-0.4` @ 7588413.

## 0. Summary of what this plan adds

Nine findings from reading the current source and the examples, each of which changes the
work rather than restating it:

| # | Finding | Where | Consequence |
|---|---------|-------|-------------|
| F1 | `logweight(ens, arg)` **already means two different things** — absolute for muca, a *delta* for heat bath / n-fold / cluster | `heat_bath.jl:57`, `site_events.jl:66`, `cluster.jl:83` | the `delta_logweight` split is a bug-class removal, not a rename — and it is what makes `linear=` deletable |
| F2 | `Multicanonical` and `WangLandau` are **live exported deprecation bindings** for the two `…Algorithm` types | `MonteCarloX.jl:239-245` | the scheme names collide with them; must be deleted in the *same* stage, not reused |
| F3 | The examples' wall time is **dominated by the ~3 s load floor**, not by kernels; measured per-example noise on those is ±20 %, not the ±5 % the header claims | `benchtimes.jl` header vs the run in §1 | the term layer's main regression risk is **latency / type explosion**, not ns/step — and the gate must be the total and the load rows, not per-example times |
| F4 | `TableMetropolis` cannot reuse `spin_flip!` because it is typed to the *concrete* `MetropolisHastingsAlgorithm`; it also violates the `ensemble(alg)` contract | `mcmc_Ising2D.jl:81-95`, `spin_flip.jl:36` | there is **no abstract driver type** to extend. Add two (§3), and ~8 lines leave the example |
| F5 | Brainstorm has two contradictory answers to **who builds the payload** — §6.1 says the system (`accept!(alg, propose!(sys,i))`), §7 says the user's sweep | `brainstorm.md` §6.1 vs §7 | settle it: the *update function* builds it from `observables(ens)` (§4) |
| F6 | `exchange!` **serializes the ensemble across MPI** inside a packet | `replica_exchange.jl:208-227` | forces the immutability invariant (§2.4) — and explains why learned terms need explicit collectives |
| F7 | Examples read ensemble **fields**: `.logweight.values`, `.histogram.values`, `.logf`, `.visited`, `.cache.val` | **30 sites across 8 files**, incl. `examples/external/sunny/` which benchtimes deliberately skips | field access is the de facto API; without accessors the term layer breaks every muca example silently, and the sunny ones are outside *both* gates |
| F8 | `logweight(alg)` returns a **callable**, and an example calls it that way | `muca_OU.jl:176` | collides with the term-level `logweight(t, x)`; needs a decision, not a coincidence |
| F9 | `muca_BlumeCapel`'s `CustomEnsemble` evaluates the **Boltzmann part absolutely, twice per step** | `muca_BlumeCapel.jl:42-44` | the term layer makes this example *faster*, not just shorter — a measurable win to claim |

And one structural claim: the brainstorm's §11 staging is right, but it has no **gates**. §6
below attaches a pass/fail criterion to each stage, built out of the two harnesses that
already exist.

## 1. Baseline reproduction and the noise floor

`examples/benchtimes.jl` reproduces on this machine (Apple M1, 8 cores, julia 1.12.6, 1
thread — the same machine that produced the committed reference): 20/20 examples ok,
**total 345.2 s vs the reference's 341.9 s, +0.97 %.** That matches the header's "~1 % on
the total" exactly.

Per example the picture is different, and it is what sets the gate. Measured deltas vs
reference:

| Class | Examples | Observed |
|-------|----------|----------|
| compute-dominated | `glauber_nonreciprocal_Ising2D`, `muca_LJgas`, `muca_OU`, `muca_sum_gaussian` | +2.3, +2.5, −2.8, −1.9 % |
| load floor | `__load_core__`, `__load_full__` | −3.5, +1.8 % |
| load-dominated | the remaining 14 | −6.4 … +20.5 % |

`reweighting.jl` was the extreme (+20.5 %); a third measurement put it at 7.92 s against
7.55 (ref) and 9.10 (run 1) — a ~±10 % spread around its own mean. So the header's "about
±5 % per example" is optimistic for the short examples, and the honest reading is:

> **This harness measures three things with three different precisions.** The total (~1 %)
> and the four compute-dominated examples (~3 %) are gates. The 14 load-dominated examples
> are a *correctness* gate (ran / failed) and nothing more — their timing noise is ±20 %
> and no API change will be visible in it.

That is not a defect; it is the instrument's resolution, and §6's G3 is written to it
rather than against it. Kernel changes at the few-percent level belong to
`benchmarks/benchmark_all.jl`.

**Who runs the gate matters.** Per §1.1, timings taken by an agent in this environment run
~1.4–1.5× slow on pure compute because of QoS/core placement, which is larger than every
threshold in G2 and G3. Those two gates must therefore be run from an interactive shell, or
compared only against a baseline captured in the *same* context. G1 (byte-identity) and the
physics columns are immune, which is another reason to lean on them.

### 1.1 `benchmarks.tsv` — reproduced, and two rows that are not references

Full regeneration of all 13 spin-system rows (2026-12-01, scratch `MCX_EXAMPLE_DATA`, so
`docs/src/data/` untouched). The hot path is *functionally unchanged* since the file was
recorded (f4af515, 2026-09-12): `MCXSpins/src` is untouched, and the only
`metropolis_hastings.jl` change is deleted comments. So anything that moved is the
environment, not the code — and that is what the run shows.

**Physics reproduces bit-for-bit.** Every MCX column is byte-identical to the committed
reference — `e_mcx` (MonteCarlo.jl, Carlo.jl, Sunny.jl), `m_mcx`/`dm_mcx` (SpinMC.jl), plus
the exact Beale referee and the C program's `c_e_site`. The reference packages' own physics
moved 1–3 % (their seeds and versions are not pinned to ours). **This is the gate**: fixed
seeds mean an API change that preserves the random streams must leave these columns
identical, exactly as G1 does for the examples.

**Timings: 9 of 13 rows within ±7 %** (8 of them within ±2.6 %) on the speedup ratio. Two
rows moved, each for a reason that makes it unusable as a stored reference:

| Row(s) | Δ speedup | Cause |
|--------|-----------|-------|
| Sunny.jl ×3 | −33 … −41 % | **Sunny got ~40 % faster.** `ref_ns` fell 31–41 % while `mcx_ns` held (−0.5, +3.0, +3.1 %). `Project.toml` pins Sunny by URL at `repo-rev = "main"`, so a regeneration silently adopts a newer, faster reference. |
| optimized C kernel ×1 | −23.5 % | **Measurement artifact of the agent's execution context**, not a regression — see below. |

**The C row: how it was diagnosed, and the general lesson.** Standalone runs of the C binary
gave 7.41 recorded → 9.38 → 10.96 / 10.93 / 10.72, on AC power with no low-power mode and
no thermal warning. The obvious reading on a fanless `MacBookAir10,1` is heat soak, and it
is **wrong**: run from Johannes' own interactive shell the same binary gives **7.677 ns/flip
(+3.6 % of reference)**. The difference is the *process context* — the agent's commands
descend from a VS Code helper process, and on Apple Silicon an inherited reduced QoS class
schedules work onto the efficiency cores. `nice` is 0 throughout and shows nothing of this.

So: **absolute ns/flip measured by an agent in this environment is not comparable to a
number recorded from an interactive shell**, and the 1.4–1.5× gap is large enough to look
exactly like a real kernel regression. Every timing in §1 carries the same caveat; the
example-timing total (+0.97 %) is unaffected only because it is dominated by process start
and package load rather than by compute.

The data also contains its own internal check, which is the reusable part:
`mcx_ising_time_seq(64, ·)` is timed in two different rows at effectively the same β (0.44
vs 1/2.269 = 0.4408), so the two must agree —

| | C row `mcx_ns` | MonteCarlo T=2.269 row `mcx_ns` | agreement |
|---|---|---|---|
| recorded | 12.276 | 12.811 | 4 % |
| new (agent context) | **18.940** | **12.170** | 56 % |

That the *same function in a fresh process* reproduced the recorded value to −0.9 % while
the C row inflated by 54 % localises the artifact without needing to know its cause. Worth
keeping as a habit: prefer a cross-check internal to one run over a comparison against a
stored number from another machine-state.

Independently of all that, `c_ceiling()` is still structurally fragile — it burns the CPU
for ~3.8 s running the C binary and *then* times MCX in the same process, which is the one
row whose two halves are not measured under equivalent conditions. Fix by timing MCX before
`c_ceiling()`, or by running the C binary in its own process.

The kernel gate is `benchmarks/benchmark_all.jl` (per-comparison factors vs
MonteCarlo.jl / Carlo.jl / SpinMC.jl / Sunny / the C ceiling). The two are complementary
and both are needed at every stage.

The *third* gate is the one already built into benchtimes and currently unused in anger:

```
julia --project=examples examples/benchtimes.jl --compare
```

Examples use fixed seeds, so **any API change that preserves the random streams must leave
every regenerated TSV byte-identical.** That is a far stronger regression test than timing,
and it catches exactly the §6.1 migration hazard — inverting `(new, old)` to `old => new`
changes every decision, so it cannot slip through.

## 2. The performance contract

Four invariants. Each is a thing to write a test for, not an aspiration.

### 2.1 Terms live in a `Tuple`, and the fold is a `Base.tail` recursion

A `Vector{AbstractTerm}` reintroduces dynamic dispatch and none of the brainstorm's §6.1
numbers survive. Beyond that: fold the terms with the explicit two-method recursion
already used in `MCXSpins/src/updates/cluster.jl:77-80` for interaction tuples —

```julia
@inline _dlw(ts::Tuple, pl) = _dlw1(first(ts), pl) + _dlw(Base.tail(ts), pl)
@inline _dlw(::Tuple{}, pl) = 0.0
```

— rather than `sum(map(...))` over a generator, which stops inlining past ~8 elements and
silently reintroduces allocation. The idiom is in the codebase; reuse it.

### 2.2 Every per-step decision is a compile-time constant

Four branches must const-fold, and each should get a `@code_typed`/`@allocated` test:

| Branch | Const-folded because |
|--------|----------------------|
| `islinear(ens)` → delta path vs pair path | structural, from the term types |
| `correction` elision via `iszero(correction)` | literal `0` default — already the established trick in `metropolis_hastings.jl:85` |
| payload field lookup by observable name | names are type parameters, resolved by `getproperty` on a `NamedTuple` type |
| `records(t)` → visit recording | scheme presence is a type, not a flag |

Note what this deletes: `ens.record_visits::Bool` (`multicanonical.jl:50`) and
`FunctionEnsemble.linear::Bool` are both *runtime* fields standing in for type information.
Both go.

### 2.3 Four call shapes — keep all four

| Shape | Who uses it | Cost |
|-------|-------------|------|
| `accept!(alg, Δ::Real)` | linear ensemble, caller tracks nothing (MCXSpins `spin_flip!`) | 2.850 ns, 1.003× hand-written |
| `accept!(alg, x::Ref, Δ)` | **caller has only a local delta but needs the absolute coordinate** — external systems (Sunny §9.1), and anything that may switch to muca/WL | scalar path + one add on accept |
| `accept!(alg, old => new)` | caller already holds both endpoints (`muca_OU`, `muca_sum_gaussian`, Bayesian θ) | 2.896 ns |
| `accept!(alg, nt::NamedTuple)` | several observables (Blume–Capel, grand canonical) | 2.897 ns |

The scalar path is first-class, not a legacy alias; the 1.003× is the number to defend, and
defending it costs nothing because the branch that selects it is free (2.2). The `Ref` form
is the one the stress tests asked for and it is strictly better than routing such callers
through the pair: same decision arithmetic as the scalar path, plus the absolute coordinate
maintained for free (§9.1). All four dispatch on disjoint positional types, so `correction`
stays an unambiguous keyword throughout.

### 2.4 Immutability invariant

> **A term is an immutable struct. A term is `isbits` if and only if it carries no learned
> state.**

This is forced, not chosen: `replica_exchange.jl:208-227` puts the ensemble into a
`NamedTuple` packet and sends it over MPI. An `isbits` `Linear{(:E,),1}` crosses the wire as
a value; a mutable one would alias on the threads path and need a serializer on the MPI
path. It also settles brainstorm §6.3 open 3 (mutate vs rebuild): **rebuild.** With slopes
in an `NTuple{N,Float64}` the rebuilt term has the identical type, so

```julia
set_parameter!(alg, :E, -β)   # alg.ensemble = rebuild(ens, :E => -β)
```

allocates nothing, triggers no recompilation, and cannot alias across replicas. Population
annealing and nested sampling both reparameterize every iteration; this is the shape that
makes that free.

The corollary is the honest half: `Binned` holds a `BinnedObject` with a mutable `values`
vector, so learned terms are *not* `isbits`, are exchanged by reference within a process,
and need explicit collectives to cross one. That is precisely why `merge_histograms!` /
`reduce_to_root!` exist and why REWL's `merge_windows` must re-sort members by their own
bounds (brainstorm §7). One invariant explains all three.

## 3. Type tree

The gap F4 identified: there is an umbrella (`AbstractMarkovChainMonteCarlo`) and concrete
drivers, and nothing in between for a user to extend. The brainstorm splits *balances* by
interface (§5.2) but leaves the *drivers* unsplit. Mirror the split one level up, so the
pairing is enforced by the type parameter:

```
AbstractAlgorithm
├── AbstractMarkovChainMonteCarlo          steps, ensemble, reset!   (reset! becomes universal)
│   ├── AbstractPairwiseAlgorithm          accept!, accept_logratio!, acceptance_rate
│   │   └── MetropolisHastingsAlgorithm{E, B<:PairwiseBalance, RNG}
│   └── AbstractSelectionAlgorithm         select!
│       └── SelectionAlgorithm{E, B<:CandidateBalance, RNG}
└── AbstractKineticMonteCarlo              next, step!, advance!
```

Two abstract layers, one per primitive (`accept!` / `select!`). Consequences:

- `spin_flip!`, `spin_exchange!` and `MCXSoftMatter`'s `translate!` retype from
  `::MetropolisHastingsAlgorithm` to `::AbstractPairwiseAlgorithm`. Custom drivers then
  inherit the whole hook chain — `TableMetropolis` keeps its two precomputed exponentials
  and deletes its `spin_flip!` copy.
- `B<:PairwiseBalance` in the signature makes "MH with a global balance" a `MethodError`
  instead of a prose warning (brainstorm §5.2 calls it a contradiction; this is where that
  becomes mechanical).
- `reset!` moves up to the umbrella, so `run_chain!`'s
  `hasmethod(reset!, Tuple{typeof(alg)})` guard goes (§13.1 minor).

**Recommendation on the §12 open 1 name:** `SelectionAlgorithm`, not
`CandidateSelectionAlgorithm`. The type's defining feature is that it *selects* where the
other *accepts*; "candidate" is already carried by `select!`'s argument, and the shorter
name generalizes to event selection from a rate vector — which the brainstorm correctly
identifies as the same operation. `HeatBathAlgorithm(rng, ens)` stays as sugar for
`SelectionAlgorithm(rng, ens, ConditionalWeights())`.

**Recommendation on open 3:** yes — `ReplicaExchange` should stop being
`<: AbstractAlgorithm`. It coordinates N drivers; it has no `steps`, no `ensemble`, and
`advance!` on it means something categorically different. It becomes a `Population`
operation (`exchange!`), which is what §7 of the brainstorm already writes.

## 4. Who builds the payload (settles F5)

The brainstorm contradicts itself here, and the choice decides whether multi-observable
models need custom update functions. They should not. **The update function builds the
payload from `observables(ens)`,** via two per-observable system hooks:

```julia
observable(sys, ::Val{:E})                       = energy(sys)                       # absolute
delta_observable(sys, ::Val{:E}, i, s, δs)       = delta_energy(sys, i, s, δs)        # delta
```

Both already exist for `:E` under their current names, so this is a generalization of the
interface rather than a new one. The builder is then today's `_accept_delta!` branch,
generalized per observable and still fully const-folded:

```julia
@inline function _entry(sys, ::Val{n}, t, i, s, δs) where {n}
    Δ = delta_observable(sys, Val(n), i, s, δs)
    islinear(t) ? Δ : (x = observable(sys, Val(n)); x => x + Δ)   # branch folds (§2.2)
end
```

What this buys, concretely: `muca_BlumeCapel.jl` loses its `CustomEnsemble` (50 lines), its
custom `spin_flip!` (10 lines) and its positional-tuple protocol, keeps the generic sweep,
and **gets faster** — the Boltzmann part rides the Δ path instead of being evaluated
absolutely twice per step (F9).

Scope boundary, stated so it does not creep: this hook serves **system-driven local
updates**, where the observable is additive and the system owns it. Hand-written chains —
every `examples/inference/*.jl`, `muca_OU`, `muca_sum_gaussian` — keep passing the payload
explicitly, which is also the only sane shape for a parameter vector `θ` (where `x => x + Δ`
is meaningless and the pair is the allocation-free form anyway, brainstorm §6.4).

This is my addition to the brainstorm and it is the one claim here with no measurement
behind it. It must be benchmarked before step 6 is committed, against the §6.1 numbers.

## 5. File layout

The current `src/ensembles/` holds five peer types, each a whole ensemble. The term layer
splits along the axis that actually matters — *what the weight is* vs *how it is learned* —
and the directory should say so:

```
src/weights/
    term.jl           AbstractTerm + the 6-method interface; observables(); the Tuple fold
    linear.jl         Linear, LinearForm (merged slopes, NTuple — the isbits fast path)
    binned.jl         Binned
    window.jl         Window, Fixed
    terms_misc.jl     LogFactorial, Func
    ensemble.jl       Ensemble{names, Terms}; `+`; getindex/coef; rebuild()/set_parameter!
    physics.jl        Boltzmann, GrandCanonical        — sugar that NAMES, never builds (rule 8)
src/schemes/
    scheme.jl         AbstractScheme <: AbstractTerm — decorator interface (record!, merge_state!)
    multicanonical.jl
    wang_landau.jl
src/algorithms/
    selection.jl      replaces heat_bath.jl
src/populations/
    population.jl     ex parallel_chains.jl; reduce_to_root!, broadcast_from_root!
```

`src/infrastructure/` then means what the brainstorm wants it to mean — runtime plumbing
only — and estimators stay in `measurements/` + `reweighting.jl`.

**The accessors step 1 owes F7**, replacing the 30 field reads. These are the public
surface the muca/WL examples actually need, and every one of them is a one-liner today:

| Today | Accessor |
|-------|----------|
| `ens.logweight` | `weights(ens)` → the `BinnedObject` (already the §7 "frozen weights" spelling) |
| `ens.logweight.values` | `get_values(weights(ens))` — `get_values` is already exported |
| `ens.histogram` / `.values` | `histogram(scheme)` / `get_values(histogram(scheme))` |
| `ens.logf` | `modification_factor(scheme)` |
| `ens.visited` | `visited(scheme)` (WL's `BitVector`; muca has `visited_range` already) |
| `sys.interactions[2].cache.val` | an MCXSpins-side observable accessor — this one is F5's `observable(sys, Val(:M2))` |

Doing this first is what makes stages 1–3 non-breaking for the examples: the accessors keep
working when the fields move into terms and schemes.

## 6. The four gates

What every step in §10 must pass. Implemented by `benchmarks/regression.jl`.

- **G1 streams** — `benchtimes.jl --compare`: every regenerated TSV byte-identical.
  Waived only where a stage *intends* to change a stream, and then the diff is reviewed
  physics-first and the TSV re-committed in the same commit.
- **G2 kernels** — `benchmarks/benchmark_all.jl`: every recorded factor within its noise;
  the Ising hand-written comparison stays ≤ 1.01×. Reproduced 2026-12-01 (§1.1), which
  exposed two harness properties that have to be respected or G2 produces false alarms:
  **(a)** the MCX *physics* columns are bit-identical run to run, so they are the real
  gate — use them, not the timings; **(b)** two of the 13 timing rows are not stable
  references at all (§1.1), so compare against a same-session re-measurement rather than
  against the committed `benchmarks.tsv`.
- **G3 latency** — `benchtimes.jl`, read at the three precisions §1 measured:
  total within **±3 %**; the four compute-dominated examples within **±5 %** each;
  `__load_core__` / `__load_full__` within **±10 %**; the 14 load-dominated examples
  **pass/fail only — no timing threshold**, because their own spread is ±20 %.
  **This is the gate the term layer is most likely to fail** (F3): every distinct term
  combination is a fresh `Ensemble` type and a fresh specialization of `sweep!`, and that
  shows up in the load rows and the total, which are the two numbers this harness resolves.
- **G4 surface** — a test that `using MonteCarloX, Plots, Distributions, StatsBase, Graphs`
  emits no ambiguity warnings, and that the public accessors of F7 exist.

All four are what `benchmarks/regression.jl` runs; G1 and the G2 physics columns decide its
exit code, G2 timings and G3 are advisory (§1 — who runs the gate matters).

**The ordered step list is §10**, which supersedes brainstorm §11's five stages: it splits
the stages into commits, puts the three non-breaking ones first, and isolates the payload
inversion into a step of its own because its failure mode is silent.

### 6.1 What the gate actually covers

Audited 2026-12-01, because "the regression script is green" is only worth something if it
touches the paths an API change moves. Of 37 example scripts, `benchtimes` discovers **20**;
the other 17 are the `*_mpi.jl` / `*_threads.jl` variants (deliberately skipped),
`examples/external/sunny/` (own environment) and `examples/todos/`.

| API-change path | Gated example | Unit suite | Verdict |
|---|---|---|---|
| linear ensemble, scalar `ΔE` | `mcmc_Ising2D`, `pt_Ising2D`, `glauber_nonreciprocal_Ising2D` | yes | **well covered** |
| nonlinear ensemble, `old => new` | `muca_Ising2D`, `muca_LJgas`, `muca_OU`, `muca_sum_gaussian` | `test_multicanonical` | **well covered** |
| `FunctionEnsemble`, pair of *vectors* | 5 × `inference/` | `test_log_density_problems` | **well covered** |
| multi-observable NamedTuple | `muca_BlumeCapel` — the **only** one in the repo | — | covered, but by a single example |
| heat bath / candidate selection | `mcmc_Ising2D` | `test_markov_chain_monte_carlo` | covered |
| **Wang–Landau** | **none** — only `external/sunny/sunny_wl.jl`, `sunny_rewl.jl`, both ungated | `test_wang_landau` | **gap** |
| **Wolff / `cluster_update!`** | **none at all** | 1 file | **gap** |
| **`NFoldRates` / `SiteEvents`** | `contact_process` (plain rates, not `NFoldRates`) | `test_site_events` | **gap** |
| **`RejectionSampling`, `ConstantEnsemble`** | **none at all** | 1 file each | **gap** |
| replica exchange over MPI | none gated (`pt_Ising2D_mpi` is skipped) | `test/mpi` | gap, pre-existing |

Two conclusions, both acted on.

**The unit suites are not optional — they are the only coverage of four paths.** Wang–Landau,
Wolff, `NFoldRates` and `RejectionSampling` are exercised by *no* gated example. The first
version of `benchmarks/regression.jl` ran examples and benchmarks only, which would have let
step 7 (schemes split from weights) rewrite Wang–Landau with nothing checking it. The script
now runs all four suites — MonteCarloX, MCXSpins, MCXSoftMatter, MCXLatticeMatter — first,
so the cheapest and broadest check fails fastest. `--no-tests` skips them for a timing-only
run.

**Step 7 owes a gated Wang–Landau example.** Unit tests prove WL still works; they do not
prove the *user-facing* WL spelling survives, which is exactly what that step changes
(`WangLandauAlgorithm(rng, bins)` → `WangLandau(Binned(:E, bins))`). A small
`examples/mcmc/wl_Ising2D.jl` refereed against Beale's exact DOS — the referee already
exists and `muca_Ising2D` already uses it — closes the last big hole and brings REWL's
spelling inside byte-identity. Added to step 7.

## 7. Open decisions I would close

| Open | Recommendation | Why |
|------|----------------|-----|
| §12.1 driver name | `SelectionAlgorithm` | §3 |
| §12.3 `ReplicaExchange <: AbstractAlgorithm` | drop it | §3 |
| §6.2 default `Binned(bins)` → `:E` | **yes** | mirrors `Boltzmann(β)`; and the one-observable case is where the bare `accept!(alg, ΔE)` spelling is legal anyway |
| §6.3 open 3 mutate vs rebuild | **rebuild** | §2.4, forced by F6 |
| §6.3 open 1 `@ensemble` at all | **park it**, as the brainstorm says — and the alternative it names (`Linear(:E => -β, :N => β*μ)`) is strictly better value: it is the same win with no macro | the macro's only gain is the linear formula; the multi-slope constructor gets it for free |
| F8 `logweight(alg)` as a callable | **drop the zero-argument callable form**; `logweight(ens, x)` and `weights(ens)` (returning the `BinnedObject`) cover both uses | a function that returns either a number or a closure depending on arity is the same conflation as F1 |
| term export collisions (`Linear`, `Binned`, `Window`, `Fixed`, `Func`) | export them, but **gate it on G4** | these are the nouns of a small DSL and deserve short names; the risk is real and cheap to measure rather than argue about |
| §12.4 name for the parameter read-back (`slope(ens, :E)`) | **`ens[:X]` → the term, `coef(ens, :X)` → its coefficient.** Reject `get(ens, :X)` | §7.1 below |

### 7.1 Reading a parameter back out of an ensemble

Three call sites want this (cluster bond probabilities, event-chain collision times, and
SmoQy's tilt — §9.2), and `slope` was the brainstorm's placeholder. Johannes rejected it;
`get(ens, :X)` is the natural next guess and is the **`merge!` mistake again** (rule 7):
`Base.get`'s contract is `get(collection, key, default)` with missing-key semantics, so a
two-argument `get` would wear a Base name while doing something else.

There *is* a clean Base contract one level down:

```julia
ens[:X]              # Base.getindex → the TERM for that observable
coef(ens, :X)        # its coefficient — gated on islinear
```

`Base.getindex` with a `Symbol` key is idiomatic, and the contract genuinely holds: every
declared observable has exactly one term, so it is total — never an error. The coefficient
is the part that *cannot* always exist (a `Binned` term has no single number), so it belongs
on a separate gated accessor rather than on indexing, which is precisely why splitting them
is better than one `slope`.

For the accessor, **`coef` from StatsAPI** — already a transitive dependency through
StatsBase, and "the coefficient of a linear form" is exactly its contract, so this is one of
the rare legitimate extensions under rule 7. `coef(ens)` returns the `LinearForm`'s slope
vector; `coef(ens, :X)` one slope.

Sign convention, which must be documented once because getting it wrong inverts the target
silently: the ensemble stores the **slope**, not the physical parameter. `Boltzmann(β)` is
`Linear(:E, -β)`, so `coef(ens, :E) == -β`. The cluster formula wants the slope directly
(`p = 1 - exp(2*coef(ens,:E)*J)`); SmoQy wants `λ = -coef(ens, :X)`. Add physics-named sugar
(`beta(ens)`) only where a physics name is actually defined, i.e. on `Boltzmann`.

One addition of my own: **`Window` needs a construction-time or chain-start check.** Its
`delta_logweight(t, old, new)` returns the new-state indicator rather than a difference,
which is correct only under the invariant "the chain starts inside the window" — otherwise
`-Inf - (-Inf) = NaN` and the chain silently dies. The brainstorm documents the invariant;
make it a `validate(ens, x0)` hook called once, so a violation is an error and not a `NaN`.

## 8. Risks

1. **Compile-time / type explosion (G3).** The highest risk, and the one the brainstorm's
   ns/step measurements cannot see. Mitigation: merge all `Linear` terms into one
   `LinearForm` at construction (so the common case is *one* term type regardless of how
   many observables), and watch the `__load_full__` row every stage.
2. **The payload hook (§4) is unmeasured.** It is my addition. Benchmark before step 6.
3. **G1 waivers accumulating.** Each waived byte-identity check is a lost regression test.
   Cap it: at most one waiver per stage, reviewed physics-first.
4. **F2 handled late.** If the scheme names land while the deprecation bindings still
   exist, old code calling `Multicanonical(rng, bins)` hits a constructor with a different
   meaning. Stage 0 must delete them.
5. **F7 silent breakage, and it is ungated.** Field access cannot be deprecated. All 30
   sites must be converted to accessors in step 1, *before* the fields move. The sharp
   edge: 5 of them are in `examples/external/sunny/`, which lives in its own environment —
   benchtimes skips it, so G1 and G3 both miss it. Either add a sunny row to the gate or
   accept that those two examples are checked by hand at every stage.

## 9. Stress test: externally-driven samplers

Answers brainstorm §10's "to be designed next" with the two cases Johannes supplied
(2026-12-01). Both are written in target notation already, so they are design input, not
working code — `attempt_exchange!`, `ensemble_index` and `advance!(sweep!, …)` exist on no
branch; today's spellings are `update!(rx, xs)` and `index`.

They are the right stress test because they are **externally driven**: Sunny and SmoQyDQMC
own the sweep, and MCX supplies only the target and the exchange. Neither uses §4's payload
hook — both pass the payload explicitly — which confirms that boundary instead of breaking
it.

### 9.1 Sunny 2D Ising, parallel tempering

```julia
function ising_replica(L::Int)
    sys = sunny_ising(L)
    # eachsite is cached: the original called Sunny.eachsite(sys) on EVERY step.
    return (spins = sys, E = Ref(Sunny.energy(sys)), sites = Sunny.eachsite(sys))
end

@inline function flip!(sys, alg, E::Base.RefValue{Float64}, sites)
    site = rand(alg.rng, sites)
    prop = Sunny.propose_flip(sys, site)
    # Only the LOCAL delta is ever computed here; accept! owns the absolute coordinate.
    accept!(alg, E, Sunny.local_energy_change(sys, site, prop)) &&
        Sunny.setspin!(sys, prop, site)
    return nothing
end

sweep!(r, alg) = (for _ in 1:length(r.sites); flip!(r.spins, alg, r.E, r.sites); end)
energies!(Es, rs) = (@inbounds for i in eachindex(rs); Es[i] = rs[i].E[]; end; Es)

function run_pt(L)
    replicas = [ising_replica(L) for _ in 1:n_replicas]
    algs = [MetropolisHastingsAlgorithm(Xoshiro(SEED + i), Boltzmann(T = kT))
            for (i, kT) in enumerate(kT_sched)]
    pop   = Population(algs)                       # SERIAL by default — see below
    hists = [BinnedObject(-2L^2:4:2L^2, 0.0; boundary = ZeroBoundary()) for _ in 1:n_replicas]
    Es    = zeros(n_replicas)                      # exchange buffer, allocated once

    for _ in 1:(pt_therm ÷ exch_interval)
        advance!(sweep!, pop, replicas, exch_interval)
        exchange!(pop, energies!(Es, replicas))
    end
    for _ in 1:pt_measure
        for _ in 1:(measure_interval ÷ exch_interval)
            advance!(sweep!, pop, replicas, exch_interval)
            exchange!(pop, energies!(Es, replicas))
        end
        for r in eachindex(replicas)
            push!(hists[ensemble_index(pop, r)], replicas[r].E[])
        end
    end
    return wham(hists, kT_sched; n_iters = 10_000), acceptance_rates(pop)
end
```

Four things this settles.

**A third `accept!` method: a tracked coordinate.** This is the design change Johannes asked
for — the kernel must be writable with `local_energy_change` as the *only* energy call, no
absolute energy anywhere in the loop:

```julia
accept!(alg, x::Base.RefValue, Δ; correction = 0) -> Bool
```

The caller supplies only the local delta. The algorithm forms whatever its terms need —
`delta_logweight(ens, Δ)` for an all-linear ensemble, `x[] => x[] + Δ` for a nonlinear one —
applies the balance, and **commits `x[] += Δ` iff the move is accepted**. So the absolute
coordinate stays outside the algorithm (brainstorm §6.1's rule holds: the `Ref` is the
caller's, created once from `Sunny.energy(sys)`), while the bookkeeping that the original
sketch did by hand disappears.

Three things fall out, and together they are why this beats both earlier spellings:

- **The linear path keeps the 3.5 ns scalar fast path**, because the decision never touches
  `x[]` at all — `logR = delta_logweight(ens, Δ)` exactly as for `accept!(alg, ΔE)`. The only
  added work is one add on accepted moves. The `old => new` form I had here before always
  paid a subtract (2.896 vs 2.850 ns); this pays less than that and does more.
- **Wang–Landau works with the identical kernel**, because a nonlinear term gets its pair
  from the tracked value. That was the stated reason the original wrote the two-argument
  form, and it is now free rather than a 1.6 % tax.
- **The absolute energy is always current** for the two things outside the loop that need
  it — the PT exchange coordinate and the WL/muca histogram — with no second code path and
  no risk of the hand-maintained `E[]` drifting out of sync with the configuration.

Dispatch is unambiguous against the other two methods (`::Real`, `::Pair`), and `!` already
signposts the mutation. Drift guard: a `check_coordinate(sys, x)` helper recomputing
`Sunny.energy(sys)` and comparing, to be called in tests and between PT stages, not in the
loop — accumulating `Float64` deltas for 10⁷ steps is exactly where a silent drift would
hide.

REWL then costs one line, with `flip!` untouched:

```julia
algs = [MetropolisHastingsAlgorithm(Xoshiro(SEED + i),
            WangLandau(Binned(:E, -2L^2:4:2L^2; boundary = NegInfBoundary())))
        for i in 1:n_replicas]
```

**Retiring `ParallelTempering(βs; …)` makes this read better, not worse.** `Boltzmann(T = kT)`
consumes the schedule directly, so the `1 ./ kT_sched` inversion at the call site
disappears. That is rule 8 paying for itself rather than costing.

**And it exposes a live defect in that sugar.** `ParallelTempering(betas; backend=nothing)`
creates "a threads backend with one thread per beta" (`replica_exchange.jl:280`), so 40
replicas silently become `ThreadsBackend(40)` on an 8-core machine. `Population(algs)` must
default to **serial** — the brainstorm's own "10⁴ walkers run serially is normal" says so,
and the current code does the opposite.

**Two allocations per step removed:** `Sunny.eachsite(sys)` was rebuilt inside `flip!` on
every step, and `energies(replicas)` built a fresh vector at every exchange.

### 9.2 SmoQyDQMC replica exchange

The custom ensemble disappears. This is the strongest single validation of the term layer:

```julia
# was: struct TiltedEnsemble + logweight method + linear_logweight method
Linear(:X, -λ)
```

A user type, two method definitions and a hand-set correctness flag collapse to one
constructor — and that flag is the **live instance** of the hazard §5 of the brainstorm
wants removed. It was set correctly here and nothing verified it; under the term layer
linearity is structural and cannot be set wrong.

```julia
function coordinate(r)
    (; x, Δτ, phonon_parameters) = r.epp
    M = phonon_parameters.M
    s = 0.0
    @inbounds for l in axes(x, 2), n in axes(x, 1)   # n innermost: column-major, as before
        s += M[n] * x[n, l]^2
    end
    return (Δτ / 2) * s        # factored OUT of the reduction: 1 multiply/element, was 2
end

function sweep!(i, replica, alg)
    λ    = -coef(ensemble(alg), :X)        # was: ensemble(alg).λ  — field access
    rung = ensemble_index(pop, i)          # Int key, not a Float64 Dict key
    if replica.λ_applied[] != λ            # re-apply only after an exchange changed λ
        replica.epp.phonon_parameters.Ω .= sqrt(λ)
        replica.λ_applied[] = λ
    end
    s = replica.state
    (accepted, s.logdetG, s.sgndetG, s.δG, s.δθ) = hmc_update!(
        replica.G, s.logdetG, s.sgndetG, replica.epp, accel[rung];
        fermion_path_integral = replica.fpi, fermion_greens_calculator = replica.fgc,
        fermion_greens_calculator_alt = replica.fgc_alt, B = replica.B,
        δG_max = 1e-6, δG = s.δG, δθ = s.δθ, rng = replica.rng)
    return accepted
end
```

Three performance points: the `Δτ/2` factoring halves the arithmetic of a reduction over
the whole phonon field; `accel` keyed by rung is an `Int` index into a `Vector` instead of
hashing a `Float64` (exact only because the λs come straight from `λ_sched` — brittle the
moment one is recomputed); and `Ω .= sqrt(λ)` was a broadcast over the whole field on
*every* sweep when λ changes only at an exchange.

`exchange!(pop, coordinate.(replicas))` passes a **non-energy** coordinate, which is the
real test of named observables: each member declares `observables(ens) == (:X,)`, so the
single declared observable implies the name — the same rule that legalises bare
`accept!(alg, ΔE)`. The bare-vector spelling therefore survives unchanged, and `exchange!`
inherits the `accept!` naming rule rather than needing one of its own. **Adopt that as a
stated rule**, not a per-call-site discovery.

SmoQy never calls `accept!`, so its member algorithm is a legitimate minimal carrier of
(ensemble, rng, balance) — the exchange decision *is* a Metropolis accept on the swap. Keep
one uniform `Population`-of-algorithms shape rather than adding a constructor that takes
bare ensembles.

### 9.3 Primitives these two demand

| Primitive | Step (§10) | Note |
|-----------|--------|------|
| `accept!(alg, E::Ref, Δ)` | **step 3** | **the one these examples actually want**: delta in, absolute tracked, scalar fast path kept, WL for free (§9.1) |
| `accept!(alg, old => new)` | **step 5** | still needed where the caller already holds both endpoints (muca_OU, muca_sum_gaussian) |
| `Linear(:X, -λ)`, `coef(ens, :X)`, `ens[:X]` | **step 4** | replaces a user ensemble type *and* a field read |
| `Population(algs)`, serial default | **step 8** | fixes the 40-threads-on-8-cores default |
| `exchange!(pop, coords)` | **step 8** | today `update!(rx, xs)` — `update!` is far too generic a verb for an exchange |
| `ensemble_index(pop, i)` | **step 8** | today `index`; load-bearing (exchange permutes ensembles) — keep the long name |
| `advance!(f, pop, replicas, n)` | **step 8** | **keep this sugar**: tighter than `with_parallel` + an inner loop, and it builds no ensemble, so rule 8 does not object. Accept both `f(replica, alg)` and `f(i, replica, alg)` via `applicable`, as `on_root` already does |
| non-`Real` exchange coordinate | **step 9** | `exchange_log_ratio` is typed `::Real` today; both cases here are scalar |

## 10. The implementation checklist

Ordered. Each step is one commit or a small series, each ends green on
`julia benchmarks/regression.jl`, and nothing later depends on a decision not yet taken.
Steps 1–3 break no API at all, which is why they come first.

### Step 0 — record the baseline (do this once, before touching anything)

Runs the four unit suites, then the 20 discovered examples with byte-identity, then the 13
spin-benchmark rows. See §6.1 for exactly what that does and does not cover.

```bash
julia benchmarks/regression.jl --record    # from an interactive shell, see §1.1
git add benchmarks/regression && git commit -m "Record API-change regression baseline"
```

After that, `julia benchmarks/regression.jl` is the gate for every step below.

### Step 1 — accessors, no behaviour change  *(no API break)*

1. Add `weights(ens)`, `histogram(scheme)`, `modification_factor`, `visited` (§5 table).
2. Rewrite all 30 field reads in `examples/` to use them — **including the 5 in
   `examples/external/sunny/`, which no gate covers** (F7, risk 5).
3. Delete the `Multicanonical` / `WangLandau` deprecation bindings (F2) — they must be gone
   before step 4 reuses those names.

Gate: regression green. This step is pure refactor, so byte-identity is guaranteed; if it
is not, the accessor is wrong.

### Step 2 — the two abstract driver types  *(no API break)*

4. `AbstractPairwiseAlgorithm` / `AbstractSelectionAlgorithm` under
   `AbstractMarkovChainMonteCarlo` (§3); `MetropolisHastingsAlgorithm` and
   `HeatBathAlgorithm` reparent onto them.
5. Retype `spin_flip!`, `spin_exchange!` (MCXSpins) and `translate!` (MCXSoftMatter) from the
   concrete type to `AbstractPairwiseAlgorithm`.
6. Move `reset!` up to the umbrella; drop `run_chain!`'s `hasmethod` guard.
7. Delete `TableMetropolis`'s duplicated `spin_flip!` in `examples/mcmc/mcmc_Ising2D.jl`
   (~8 lines) and give it a `Boltzmann(β)` field so `ensemble(alg)` stops lying (F4).

Gate: regression green **and** `mcmc_Ising2D.jl` shorter. That example is the acceptance
test for this step.

### Step 3 — `accept!(alg, x::Ref, Δ)`  *(additive)*

8. Add the method (§2.3, §9.1) on top of today's ensembles — it needs only
   `linear_logweight`, which already exists, so it lands before the term layer.
9. Port `examples/external/sunny/` to it; add `check_coordinate` and call it in tests.

Gate: regression green. This is the step that makes the Sunny kernel
`local_energy_change`-only, and it is worth having early because it is the shape every
later example uses.

### Step 4 — the term layer  *(API break — brainstorm stage 1)*

10. `src/weights/`: `AbstractTerm` + the 6-method interface, `Linear`/`LinearForm`,
    `Binned`, `Window`/`Fixed`, `LogFactorial`, `Func`, `Ensemble` + `+`.
11. `Base.getindex(ens, :X)` → term; `coef(ens, :X)` → coefficient, gated (§7.1).
12. `Boltzmann`, `GrandCanonical` as naming sugar; `BoltzmannEnsemble` → deprecated alias.
13. Delete `FunctionEnsemble`'s `linear=` flag and `assert_linear_ensemble`'s flag reading —
    linearity becomes structural.
14. Retire the ensemble-building constructors (brainstorm §5.5).

Gate: regression green, **plus** the latency rows — this is where type explosion would show
(F3, risk 1). Also the first step where a stream change is conceivable; if byte-identity
breaks, find out why before re-recording.

### Step 5 — the payload inversion: `accept!(alg, old => new)`  *(API break — the riskiest step)*

Its own step, because it is one mechanical change with one serious failure mode, and
bundling it with anything else makes the review useless.

15. Add `accept!(alg, p::Pair; correction = 0)`, implemented on the term layer's pair rule
    `delta_logweight(t, old, new)` — so `Linear` gives `c*(new - old)` and `Binned`/`Func`
    two absolute lookups (brainstorm §6.4).
16. Migrate **all 17 live call sites** (inventory below) from `accept!(alg, new, old)` to
    `accept!(alg, old => new)`.
17. **Delete arity-3 in the same commit** and make it a loud `MethodError`, never a
    deprecation: today's order is *new first*, `old => new` reads the other way, and an
    inverted `logR` silently samples the wrong distribution.
18. Fix the 6 docstrings/comments that *teach* the old order — they are worse than the call
    sites, because they propagate it into user code.

**Inventory.** 15 example + 2 library call sites, and the distinction that matters is
whether the byte-identity gate can see them:

| Where | Sites | Gated by G1? |
|-------|-------|--------------|
| `inference/{coin_flip,gaussian,sir,eight_schools,house_price_prediction×2}.jl` | 6 | yes |
| `mcmc/{muca_OU,muca_sum_gaussian}.jl` | 2 | yes |
| `infrastructure/{parallel_chains_threads,parallel_chains_mpi,checkpointing,checkpointing_mpi,checkpointing_threads}.jl` | 5 | **no** — benchtimes skips `*_mpi.jl`/`*_threads.jl` |
| `external/sunny/sunny_wl.jl` | 1 | **no** — separate environment |
| `MCXSpins/src/updates/spin_flip.jl:27` (`_accept_delta!`), `MCXSoftMatter/src/updates/translate.jl:18` | 2 | yes, indirectly |
| docstrings: `step_size.jl`, `abstract_ensemble.jl:73`, `metropolis_hastings.jl:75`, `spin_flip.jl:6`, `translate.jl:10`, `sunny_wl.jl:54` | 6 | no |

`mcmc/muca_BlumeCapel.jl:78` is deliberately **not** in this list: it passes a positional
*tuple* pair `(H_new, H_old)`, so it migrates to the NamedTuple form in step 6, not here.

**The gate has a hole, and this is the step where it matters.** Six of the 17 sites sit
outside byte-identity — the `*_mpi.jl` / `*_threads.jl` scripts and `external/sunny`. For
those, inversion is caught by nothing automatic. So this step additionally requires: run
each of the 6 by hand before and after, and diff their output. An inverted `logR` on a
Boltzmann target shows up immediately as the energy moving the wrong way with temperature,
so the check is cheap — but it has to be done deliberately.

Gate: regression green (which covers 11 of 17), **plus** the manual diff of the 6 ungated
scripts. Also keep one `@test_throws MethodError accept!(alg, 1.0, 2.0)` so the removal
cannot silently regress.

### Step 6 — named observables and the NamedTuple payload  *(API break — stage 2)*

19. `observables(ens)` as a compile-time tuple; `Binned(bins)` defaults to `:E`.
20. `accept!(alg, nt::NamedTuple; correction = 0)`, with per-term lookup by name (type
    parameters, so it const-folds — §2.2); extra fields ignored, missing ones an error that
    names the observable; a positional `Tuple` errors with a pointer to the NamedTuple form.
21. The `observable` / `delta_observable` hooks and the generic payload builder (§4), so a
    multi-observable system needs no custom update function.
22. Extend the single-declared-observable rule to `exchange!`, so the bare-vector spelling
    keeps working (§9.2).

Acceptance test: `mcmc/muca_BlumeCapel.jl:78` — the only multi-observable call site in the
repo — becomes `accept!(alg, (E_pair = ΔE, M2 = M2 => M2 + ΔM2))` and its positional-tuple
protocol disappears. Nothing else exercises the NamedTuple, so if that example is not
simpler afterwards, this step has no justification.

### Step 7 — schemes split from weights  *(API break — stage 3)*

23. **Add `examples/mcmc/wl_Ising2D.jl` first** (§6.1): Wang–Landau has no gated example,
    so this step would otherwise be unchecked at the API surface. Referee it against Beale's
    exact DOS, as `muca_Ising2D` already does.
24. `src/schemes/`: `AbstractScheme <: AbstractTerm` decorator, `Multicanonical`,
    `WangLandau`, with `records`/`record!`/`update_logweight!`/`merge_state!`.
25. Rewrite `muca_BlumeCapel.jl` to `Linear(:E_pair, -β) + Multicanonical(Binned(:M2, …))`.

Gate: regression green, **and** `muca_BlumeCapel` both shorter (−60 lines) and *faster* —
its Boltzmann part stops being evaluated absolutely twice per step (F9). If it is not
faster, the linear fast path is not being taken.

### Step 8 — populations  *(API break — stage 4)*

26. `Population` (ex `ParallelChains`), **serial by default** (§9.1 defect).
27. `reduce_to_root!` / `broadcast_from_root!`; drop the `Base.merge!` extension; add the
    backend-portability test that `test_parallel_ensembles.jl` currently contradicts (§5.4).
28. `exchange!` (ex `update!`), `ensemble_index` (ex `index`),
    `advance!(f, pop, replicas, n)` accepting both callback arities (§9.3).
29. Retire `ParallelMulticanonical` and `ParallelTempering`.

Gate: regression green; the PT and parallel-muca examples are the acceptance tests.

### Step 9 — additive, can slip

30. `select!` + `SelectionAlgorithm`; Suwa–Todo.
31. `coef`-based cluster bond probability (answers the `cluster.jl:84` `@REVIEW`).
32. REWL helpers `windows` / `all_flat` / `merge_windows`; `resample!` + population annealing.

### Two fixes to the harness itself, worth doing at step 0

- `c_ceiling()` times MCX immediately after a 3.8 s C burn — the one row whose halves are
  not measured under equivalent conditions (§1.1). Time MCX first, or fork the C binary.
- Pin Sunny in `benchmarks/Sunny/Project.toml`; `repo-rev = "main"` silently changed the
  reference by 40 % between September and now (§1.1).
