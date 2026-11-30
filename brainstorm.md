# MonteCarloX.jl — concepts and naming

Distilled from the 2026-11-28/29 brainstorm; revised 2026-11-30.
Scope: vocabulary and the shape of the docs/API tree. No code or docs touched yet.
Next session: design the §10 stress cases for real.

## 1. Four axes

| Axis | Values | Lives in |
|------|--------|----------|
| Sample correlation | independent draws · one chain · interacting population | algorithm class |
| Time | discrete step · continuous time with waiting times | algorithm |
| Decision rule | pairwise accept/reject · candidate selection | balance family (§5.2) |
| Weight | fixed · learned · windowed · parameter-indexed | ensemble |

- Gillespie ≡ n-fold way: same jump chain, continuous-time reading of the same balance.
- muca · WL · umbrella · metadynamics · simulated tempering: one axis (weight), not five algorithms.
- Replica exchange and population annealing: collective ops, not new chain dynamics.
- Equilibrium is **not** simply "has a balance slot" — it also requires the payload
  coordinate to be a *state function*. Three cases in §5.3; the nonreciprocal Ising model
  carries an ensemble and a balance yet has no π (§13.2). Where there is no balance at all,
  absence is the representation — `ensemble(alg)` is already undefined for `Gillespie`.

## 2. The five names

| | Concept | Role | Type today |
|---|---------|------|------------|
| noun | **System** | state, proposals, observables | `AbstractSystem` |
| noun | **Ensemble** | target log-weight over observables | `AbstractEnsemble` |
| noun | **Algorithm** | drives one chain: ensemble × balance × rng × counters | `AbstractAlgorithm` |
| plural | **Population** | many algorithms + collective ops | `ParallelChains` |
| slot | **Balance** | how a weight ratio becomes a decision | `BalanceFunction` |

Support layers, not nouns in the loop: **Estimators** (`reweight`, WHAM, `ess`, autocorrelation
— consume samples, never produce them), **Event sources** (rate ledgers, trees, queues — cost,
not method), **Runtime** (schedules, checkpointing, parallel backends, RNG).

## 3. Taxonomy (and therefore the docs tree)

```
Direct sampling                    independent draws, no chain
    simple · importance · rejection
Markov chain Monte Carlo
    discrete time
        pairwise accept/reject     MetropolisHastings engine (Metropolis · Glauber)
        candidate selection        heat bath / Gibbs · Suwa–Todo · multiple-try
        proposals                  local · cluster · HMC/MALA
        weight schemes             fixed · flat-histogram · windowed · tempered
    continuous time (event-driven) Gillespie ≡ n-fold · queues · thinning
Populations                        collective ops: exchange! · resample!
    replica exchange · population annealing · SMC · nested sampling
Estimators                         reweight · WHAM · ESS · logZ · autocorrelation
```

Both relocations are documentation catching up with the code: muca/WL are already
MH + adaptive ensemble, and `ReplicaExchange` already wraps a `ParallelChains`. Only two
code defects fall out — `ReplicaExchange <: AbstractAlgorithm` (a coordinator over N
algorithms is not one chain's driver) and `ParallelChains`'s docstring promising a *shared*
target that PT already violates. `ParallelMulticanonical` is only a validating
constructor, so it retires for free.

## 4. Naming rules

1. Name the mechanism, not a judgement: "direct", not "basic".
2. Rename only where the current name misleads (`linear_logweight`,
   `AbstractKineticMonteCarlo` are accurate — they stay).
3. The type tree is not the taxonomy. Prose carries the taxonomy, types carry dispatch.
4. One concept, one place: weights in terms, learning in schemes, execution in backends.
5. Physics names survive as constructors: `Boltzmann(β) == Linear(:E, -β)`.
6. `…Algorithm` marks a chain driver; composable terms carry no suffix.
7. Extend a `Base` function only when the semantics match its contract. A shared name
   makes two different operations look like one — see `merge!` (§5.4).
8. **An algorithm constructor never builds an ensemble.** Sugar may *name* an ensemble,
   never hide one: `Boltzmann(β)` is good, `MetropolisAlgorithm(rng; β)` is not. The
   target is the one thing a reader must always see at the call site.

## 5. Naming decisions

| Today | Proposed | Why |
|-------|----------|-----|
| "Basic sampling" | **Direct sampling** | mechanism, not judgement; frees "importance sampling" for reweighted direct draws |
| `*Ensemble` types as peers | **terms**: `Linear(:E,-β)`, `Binned(:M,bins)`, `Window(:E,lo,hi)`, `Func(:θ,f)`; `Ensemble` = their sum | `ln w = Σ f_k(O_k)` is the only composition rule |
| `FunctionEnsemble(f; linear=true)` | `Func(:θ, f)` or an explicit `Linear` | a hand-set correctness flag; linearity must follow from structure |
| `MulticanonicalEnsemble` / `WangLandauEnsemble` | `Binned` term **+** adaptation scheme `Multicanonical` / `WangLandau` | the bundling forces WL's bespoke `accept!` and the awkward parallel merge |
| `Tabulated` (first draft) | **`Binned`** | matches `BinnedObject`/`DiscreteBinning`; a table need not be binned |
| `BalanceFunction` | **`Balance`** + families `PairwiseBalance` / `CandidateBalance` | split by interface; reversibility becomes a trait (§5.2) |
| `ParallelChains` | **`Population`**; `Parallel`/`with_parallel` stays execution-only | §5.1 |
| `accept!(alg, ΔE)` / `accept!(alg, new, old)` — two shapes | one **payload**: `Real` delta or `old => new` pair per observable, named by `observables(ens)` | removes `_accept_delta!` and tuple-position coupling at no runtime cost; one arity (§6.1) |
| `merge!(values, op, pc)` extending `Base.merge!` | **`reduce_to_root!`** / **`broadcast_from_root!`**, uniform across backends; drop the Base extension | not Base's contract, and the two backend methods disagree (§5.4) |
| "Infrastructure" docs section | split **Estimators** / **Runtime** | estimators are method, checkpointing is plumbing |
| `AbstractKineticMonteCarlo` | keep type; docs title "continuous time (event-driven)" | room for renewal / time-dependent clocks |

### 5.1 `Population`

`Replicas` presumes the PT reading; `Parallel` names execution, which must stay separable
(10⁴ walkers run serially is normal; uncoupled parallel chains are just R̂). `Chains` would
read best but **resampling breaks the invariant** — after `resample!` a member's history is
a lineage spliced from several ancestors, not one chain — and it collides with the
ecosystem's `MCMCChains.Chains` (a container of *samples*; not a dependency of ours, but a
reader-expectation problem under the planned interop). `Population` already names the docs
class, is agnostic about what members mean, and is parallelism-independent. Cost: physicists
say "replicas" for PT.

### 5.2 Balance splits by interface

"MH with global balance" is a contradiction — MH *is* pairwise accept/reject. But splitting
on detailed-vs-global is also wrong: it would separate heat bath from Suwa–Todo, which share
an interface. Split there instead:

| Family | Consumes | Produces | Members | Reversible |
|--------|----------|----------|---------|------------|
| `PairwiseBalance` | one scalar `logR` | probability or rate | `MetropolisBalance`, `GlauberBalance` (≡ Barker) | yes, by construction |
| `CandidateBalance` | log-weights over all candidates | an index | heat bath/Gibbs, Suwa–Todo, multiple-try | heat bath yes, Suwa–Todo no |

`f(logR)/f(-logR) = exp(logR)` is then the law of `PairwiseBalance` — it *is* detailed
balance (Hastings' 1970 acceptance functions). Detailed vs global demotes to a documented
trait `reversible(b)`, which never dispatches.

The second driver is heat bath generalized: `HeatBathAlgorithm` is already a
`CandidateBalance` driver with one hard-coded member, so Suwa–Todo needs no new type. Name
(open): `CandidateSelectionAlgorithm` (recommended, `HeatBathAlgorithm` stays sugar) ·
`AllocationAlgorithm` (Suwa–Todo's own "geometric allocation") · keep `HeatBathAlgorithm`
as the driver (least churn, reads as oddly as what we rejected).

Payoff: selecting which event fires from a rate vector is the *same operation*. `next_event`
on `EventRateTree` is already a candidate-selection sampler — the event handlers are this
family's efficient implementations, which is what justifies `EventRateTree` in core.

### 5.3 No balance

| Situation | Balance | Target |
|-----------|---------|--------|
| Non-reversible, stationary — lifted, Suwa–Todo, ECMC, zig-zag | global only | yes, π is the input |
| Rejection-free equilibrium — n-fold, `NFoldRates` | detailed, read as a rate | yes, via ensemble × balance |
| **Non-integrable local coordinate** — nonreciprocal / vision-cone Ising | pairwise, applied to a *local* ΔE | **no** — the update *defines* the model (§13.2) |
| **Model-given rates** — Gillespie, contact process, Hawkes, driven/aging | **none** | **no** — rates *are* the model |

Row 3 is the honest "no balance": nothing to satisfy, because no π was specified; the
stationary distribution, if any, is an output. The code already splits this way —
`NFoldRates` derives rates from `balance ∘ ensemble`, `ReactionEvents`/`SiteEvents` take
them from the model. Docs must say: **stationary ≠ equilibrium** (a contact process above
threshold has a NESS), and whether model-given rates happen to satisfy detailed balance is
a property of the model that the package never asserts.

### 5.4 `merge!` is a live hazard, not just a name

`parallel_backends.jl:13` does `import Base: size, merge!`; `parallel_chains.jl` adds
`merge!(values, op, pc)`. Three defects, worst first:

1. **The two backend methods disagree.** Threads returns `reduce(op, values)` and mutates
   nothing; MPI does an in-place `Allreduce!` and returns the mutated array. So
   `merge!(v, +, pop); use(v)` is correct under MPI and silently uses un-merged data under
   Threads — no error, wrong numbers. `test/test_parallel_ensembles.jl` already calls it
   both ways (line 37 takes the return value, line 64 relies on the mutation), which is the
   proof that no call site is backend-portable. That blocks the "one script across
   Threads/MPI/Distributed" goal directly.
2. **Two reduction conventions coexist.** `merge_histograms!` reduces *to root*
   (`MPI.Reduce!`); `merge!` reduces *to all* (`MPI.Allreduce!`). Nothing in either name
   says which, and they are the same concept.
3. **It is not `Base.merge!`'s contract.** Base merges collections into `dest` and returns
   `dest`; this takes an operator and a context object, and on the Threads path the `!` is
   not even true.

Fix: drop the Base extension and name the primitives by direction, with semantics identical
across backends (mutate the destination, return it):

```julia
reduce_to_root!(pop, values, op)        # members → root
broadcast_from_root!(pop, values)       # root → members
```

`merge_histograms!` / `distribute_logweight!` become scheme-level sugar over these, and
`merge!` leaves the exports (one test is the only caller). General rule worth adopting:
**extend a `Base` function only when the semantics match its contract** — otherwise the
shared name makes two different operations look like one.

### 5.5 Sugar: what goes, what stays

Applying rule 8 to every convenience constructor in `src/`. The cut is sharp: sugar that
builds an ensemble goes; sugar that *names* one stays.

| Constructor | Verdict |
|-------------|---------|
| `MetropolisAlgorithm(rng; β)`, `GlauberAlgorithm(rng; β)`, `HeatBathAlgorithm(rng; β)` | **remove** — each silently builds `BoltzmannEnsemble(β=β)` |
| `MulticanonicalAlgorithm(rng, bins)`, `WangLandauAlgorithm(rng, bins; logf)` | **remove** — build an ensemble from bins. Write `MetropolisHastingsAlgorithm(rng, Multicanonical(Binned(:E, bins)))` |
| `NFoldRates(; β)` | **remove** the keyword form; keep `NFoldRates(ens; balance)` |
| any `…Algorithm()` defaulting to `Random.GLOBAL_RNG` | **remove** — the rng is explicit in every example already |
| `MetropolisAlgorithm(rng, ens)`, `GlauberAlgorithm(rng, ens)`, `HeatBathAlgorithm(rng, ens)` | **keep** — these name a *balance*, with the ensemble explicit |
| `Boltzmann(β)`, `GrandCanonical(; β, μ, V)` | **keep** — ensemble-level sugar, the blessed kind |
| `Gillespie(rng)` | **keep** — no ensemble to hide (§5.3) |
| `ParallelMulticanonical(backend, alg)` | **remove** — a validating constructor over `ParallelChains` |
| `ParallelTempering(βs; seed, rng, backend)` | **your call** — it builds N ensembles *and* N rngs, so rule 8 says remove; the replacement is the two lines below, which is already what the REWL and parallel-chains examples write by hand |

```julia
algs = [MetropolisHastingsAlgorithm(Xoshiro(seed + i), Boltzmann(β)) for (i, β) in enumerate(βs)]
pop  = Population(backend, algs)                       # set_betas still builds the ladder
```

## 6. The weight layer

```
ln w(x) = Σ_k f_k(O_k(x))
```

| Term | Form | Linear | Records visits |
|------|------|--------|----------------|
| `Linear(obs, slope)` | `slope·O` | yes | no |
| `Binned(obs, binning)` | binned `W(O)` | no | yes |
| `Window(obs, lo, hi)` / `Fixed(obs, x0)` | `0` inside, `-Inf` outside | no | no |
| `LogFactorial(obs)` | `-ln O!` | no | no |
| `Func(obs, f)` | arbitrary | no | no |

```julia
Boltzmann(β)              = Linear(:E, -β)
GrandCanonical(; β, μ, V) = Linear(:E, -β) + Linear(:N, log(exp(β*μ)*V)) + LogFactorial(:N)
```

- `Linear` terms merge at construction: the Δ path stays one dot product.
- A nonlinear term makes the Δ-form `accept!` a compile-time error, not a silent bias.
- Adaptation is attached, not embedded: `Multicanonical(term)`, `WangLandau(term)`, later
  metadynamics and TMMC (needs `record_transition!` beside `record_visit!`).
- `LogFactorial` is what makes the grand-canonical "Jacobian" disappear (§10.4). Nonlinear,
  but `Δ = -ln(N+1)` is closed form, so it rides the two-argument path — no new trait.

### 6.1 The `accept!` payload — design target

State stays in the System: the algorithm caches nothing. One argument, whose value per
observable is either a **delta** (`Real`) or an **endpoint pair** (`old => new`). Linear
terms take either; nonlinear terms require the pair. That is the whole protocol.

```julia
accept!(alg, ΔE)                             # single observable, linear — today, unchanged
accept!(alg, E => E + ΔE)                    # single observable, nonlinear (muca)
accept!(alg, (E = ΔE, N = N => N + 1))       # mixed: delta where linear, pair where not
accept!(alg, θ => θ_new)                     # Bayesian: Fn is nonlinear, pair of vectors
accept!(alg, propose!(sys, i))               # the system returns the payload
accept_logratio!(alg, logR)                  # bespoke target (pseudo-marginal, HMC)
```

Three methods, one positional argument each, disjoint types — no ambiguity:

```julia
accept!(alg, Δ::Real;      correction = 0)   # single observable, linear term only
accept!(alg, p::Pair;      correction = 0)   # single observable, any term
accept!(alg, pl::NamedTuple; correction = 0) # named payload, any number of observables
```

With exactly one declared observable the name is implied (checked at compile time), which
is why the bare forms exist at all: a one-field NamedTuple needs an ugly trailing comma,
`accept!(alg, (E = E => E + ΔE,))`.

**Syntax trap:** `accept!(alg, E = E => E + ΔE)` is *not* a NamedTuple — Julia parses a
bare `name =` in an argument list as a **keyword argument**. The NamedTuple needs its own
parentheses. And the payload must stay positional rather than keyword-based, because
`correction` is already a keyword and the observable namespace is user-defined: an
observable named `correction` would collide with an option. A positional `Tuple` is
deliberately unsupported (that is the position coupling §5 removes); it should error with a
pointer to the NamedTuple form.

Measured (Julia 1.12, `Linear(:E)` + `LogFactorial(:N)`, terms in a `Tuple`, 0 allocations
throughout):

| Form | ns/call |
|------|---------|
| absolute pair, each term evaluated twice | 173 |
| **payload + per-term delta rules** | **11.2** |
| same, fields written in the other order | 11.2 |
| all-linear scalar fast path | 3.5 |

So call-site shape and evaluation strategy are independent: NamedTuple field names live in
the type and resolve at compile time (11 LLVM lines, no runtime calls), and the 43× was
*absolute evaluation of a nonlinear term*, not the container.

**No regression for Ising.** Full Metropolis kernel (Xoshiro, downhill short-circuit,
2×10⁷ steps, identical RNG stream and identical decisions):

| | ns/step | vs hand-written |
|---|---------|-----------------|
| hand-written Boltzmann (C-equivalent kernel) | 2.841 | — |
| single `Linear` term, scalar `ΔE` | 2.850 | 1.003× |
| same term, `old => new` payload | 2.896 | 1.019× |
| two `Linear` terms, NamedTuple of deltas | 2.897 | 1.020× |

The scalar path is therefore kept as a first-class method, not a legacy alias, and the
compile-time linearity branch in MCXSpins' `_accept_delta!` stays — it is free and it is
what keeps the 1.003× guarantee. (Even always sending the pair would cost only ~2%, but
there is no reason to spend it.)

Consequences:

- Every term implements `delta` (§6.4); absolute `value` is for initialization and
  diagnostics only.
- Terms must live in a `Tuple`, never a `Vector` — a `Vector` reintroduces dynamic dispatch
  and none of these numbers hold.
- Single-observable ensembles need no NamedTuple at all, so most examples keep today's
  spelling and the all-linear scalar path is just the degenerate case.
- One arity replaces two shapes, so `correction` stays a keyword with nothing ambiguous.
- A nonlinear term handed a bare delta errors immediately, naming the observable (trait
  dispatch → `MethodError`; the check const-folds away).
- **Migration hazard:** today's form is `accept!(alg, arg_new, arg_old)` — *new first* —
  while `old => new` reads the other way, and an inverted `logR` silently samples the wrong
  distribution. Remove the two-argument form in the same stage; make arity 3 a loud error,
  not a quiet deprecation.

### 6.2 Observable names

`Binned(:E, bins)` is **not** accessed by a state variable. `:E` names an *observable* — a
scalar coordinate of the state — and the binning maps that value to a bin. The symbol is the
contract between the system (which produces observables) and the ensemble (which consumes
them):

- `observables(ens)` is the declared tuple of names, a compile-time constant.
- The payload supplies them **by name**. Missing → error naming the observable. **Extra
  fields are ignored**, so one payload can serve several ensembles — which is what lets
  `accept!(alg, propose!(sys, i))` work across a replica-exchange ladder and lets a
  composite ensemble's terms each take their own part.
- Names are type parameters (`Binned{:E}`), so lookup and reordering resolve at compile
  time — measured free in §6.1.
- With exactly one declared observable the name is implied, which is what makes the bare
  `accept!(alg, ΔE)` and `accept!(alg, E => E')` forms legal.

The same name is what the adaptation scheme records visits in, and what `reweight` later
uses to map back to another ensemble. Open: default `Binned(bins)` to `:E`, mirroring
`Boltzmann(β)`.

### 6.3 `@ensemble` — parked

Deferred until the term layer is built and used; nothing below depends on it. Recorded here
because the analysis is done and the two dead spellings are worth not rediscovering.

Two spellings from the first sketch do not work, which narrows the design usefully:

- `lo ≤ E ≤ hi` → **impossible**. Julia lowers a chained comparison to `&&`, which demands
  an actual `Bool`; a placeholder cannot be returned from it. Windows must be written as a
  constructor call.
- `w(M2)` with `w::BinnedObject` → only works under *runtime tracing*, and is ambiguous
  (is `w` a term constructor or an ordinary function?). It needs `Binned(M2, w)`.

Once windows and binnings are constructor calls, the remaining job is small: **the macro's
only real win is writing the linear part as a formula.** Everything else is already as
short as the algebra.

```julia
@ensemble canonical(E)      = -β*E
@ensemble blume(E_pair, M2) = -β*E_pair + Binned(M2, w)
@ensemble gc(E, N)          = -β*E + β*μ*N + LogFactorial(N)
@ensemble nested(θ, logL)   = Func(θ, logprior) + Window(logL, logL_min, Inf)
```

**Mechanism — walk the AST, do not trace.** The macro binds nothing at runtime and needs no
placeholder type or operator overloads.

*How does it know that in `-β*E_pair` the observable is `E_pair` and the coefficient is `β`?*
**The signature is the declaration.** `blume(E_pair, M2)` declares `(:E_pair, :M2)`, so
walking the product the macro asks of each factor only: is this symbol in the argument list?
`E_pair` is → observable; `β` is not → coefficient, spliced verbatim. Purely syntactic. The
whole expansion is

```julia
blume = Ensemble((:E_pair, :M2), (Linear(:E_pair, -β), Binned(:M2, w)))
```

with `-β` and `w` the original expressions, evaluated in the caller's scope at that line.
This is also the macro's real justification: it is the only place the observable names are
stated once rather than repeated as symbols.

| Source | Emitted |
|--------|---------|
| product with exactly one bare declared name, rest observable-free | `Linear(:name, <product of the rest>)` |
| `T(E, args...)` — one bare declared name inside a call | `T(:E, args...)`, for *any* callee |
| `a + b`, `a - b` over the above | the merged sum; `-` negates a `Linear` |
| `-β*(E + N)` | distributes — physics formulas are written this way |

Errors at expansion, each quoting the offending subexpression:

- `-β*E*E`, `-β*E^2` — two observable factors in one product is not linear.
- `-β/E` — observable in a denominator.
- `-β*Binned(E, w)`, `-Binned(E, w)` — scaling or negating a non-`Linear` term; fold the
  factor into the term. (A `Scaled` wrapper could come later if it is ever wanted.)
- `@ensemble f(E, N) = -β*E` — declared observable `N` is unused, so `observables(ens)`
  would over-state what the payload must supply.

One deliberate non-error: `T(E, …)` is emitted for any callee, not a whitelist, so a
user-defined `MyTerm(E, p)` works with no registration. The cost is that one error class
moves from expansion to compile time — `-β*sin(E)` fails at expansion (scaling a non-Linear
term) but a bare `sin(E)` fails as a `MethodError` naming `:E`.

Why an AST walk beats tracing: tracing's extra generality is exactly what we do not want —
a `Func` fallback that silently loses linearity (no Δ path) and visit recording
(multicanonical quietly stops learning).

Open for discussion:

1. Is it worth a macro at all, given the win is confined to linear formulas? The
   alternative is multi-observable sugar: `Linear(:E => -β, :N => β*μ)`.
2. `@ensemble name(args) = body` defines a *value* (callable, with
   `observables(gc) == (:E, :N)`). Emit a plain assignment and let the user write `const`.
3. Parameters are captured by value, so reparameterization (population annealing, nested
   sampling) either rebuilds the ensemble each schedule step — same type, no recompilation,
   one small allocation — or mutates the term via `set_parameter!`. The latter needs
   `Linear` to be mutable; decide which.
4. The macro must emit a term tree *identical* to the hand-written algebra, testable as an
   equality. That test is the acceptance criterion.

### 6.4 Term interface

Six methods, named in the vocabulary that already exists — `logweight` and
`linear_logweight` are exported today and MCXSpins already imports them, and
`delta_logweight` mirrors the system-side `delta_energy` exactly:

```julia
obsname(t)                   -> Symbol   # type parameter, never a field lookup
islinear(t)                  -> Bool     # structural; islinear(ens) = all(islinear, terms)
delta_logweight(t, Δ)        -> Real     # from a bare delta  — LINEAR TERMS ONLY
delta_logweight(t, old, new) -> Real     # from a pair        — every term
logweight(t, x)              -> Real     # absolute: initialization, diagnostics, reweighting
records(t)                   -> Bool     # true only for adaptation schemes
```

Not `delta`/`value`, as an earlier draft had it: MCXSpins already uses `delta(t, spins, i,
s_new)` for the *interaction* payload protocol. The qualified imports mean that is not a
hard error today, but one generic name with two unrelated meanings across sibling packages
is a trap, and `delta_energy` / `delta_logweight` reads as the pair it is.

**Two `delta_logweight` methods, not one.** The earlier draft said `(term, old, Δ)`; that is
wrong for a vector-valued observable. With `Func(:θ, logposterior)` and a payload
`θ => θ_new`, converting to a delta means `θ_new - θ` — an allocation per step — and then
`f(θ + Δ)` recomputes what the caller already has. The pair form keeps `Func`
allocation-free: it is just `f(new) - f(old)`. So the pair payload is not only a
convenience; for non-scalar observables it is the *only* allocation-free shape.

| Term | `islinear` | `delta_logweight(t, Δ)` | `delta_logweight(t, old, new)` | `records` |
|------|-----------|---------------|----------------------|-----------|
| `Linear(:E, c)` | **true** | `c*Δ` | `c*(new - old)` | false |
| `Binned(:E, b)` | false | — (errors) | `b[new] - b[old]`, two O(1) lookups | false |
| `Func(:θ, f)` | false | — | `f(new) - f(old)`, no arithmetic on the state | false |
| `LogFactorial(:N)` | false | — | closed form: `-log(new)` when `new == old+1` | false |
| `Window(:E, lo, hi)` | false | — | `isin(new) ? 0.0 : -Inf` | false |

Two structural rules:

- **`Linear` terms merge at construction** into one `LinearForm` holding a slope per
  observable (same observable twice ⇒ slopes add), so the all-linear Δ path is one dot
  product. This is what buys the 1.003× in §6.1.
- **An adaptation scheme is a decorator on a term, and is itself a term.**
  `Multicanonical(Binned(:E, bins))` forwards `obsname`/`islinear`/`delta`/`value` to the
  wrapped term and adds `records → true`, `record!`, `update_logweight!`,
  `merge_state!`. That is why it composes inside a sum (the Blume–Capel template) with no
  special case, and why freezing weights is just dropping the decorator (§7).

`Window` carries the invariant that the chain starts inside the window; otherwise
`-Inf - (-Inf)` is `NaN`. Returning the new-state value alone rather than a difference is
deliberate, and must be documented on the term.

Naming the escape hatch: **`Func`**. `Function` is impossible — it is `Base.Function`, the
supertype of every function, so exporting it would break any user's `f::Function`
annotation (rule 7, the `merge!` hazard again). `Callable` shadows the unexported
`Base.Callable`. `Fn` works but is the only abbreviation among `Linear`/`Binned`/`Window`.

## 7. Templates

Every method built so far, in the target notation, minimal form. Trailing comments give
the sugar (where it exists) and today's spelling (where it differs). The loop body is
spelled out once, in the first template; the rest use `spin_flip!` / `sweep!`.

### Direct sampling

```julia
xs = rand(rng, p, n)                                   # simple:     q = p
iw = reweight(xs, q, logp)                             # importance: w = p/q
mean(xs, weights(iw)), ess(iw), log_normalization(iw)
alg = RejectionSampling(rng, envelope, target)         # rejection:  keep w.p. p/(Mq)
```

### Metropolis, canonical

```julia
alg = MetropolisHastingsAlgorithm(rng, Linear(:E, -β), MetropolisBalance())
for _ in 1:nsweeps, _ in 1:nsites(sys)
    i     = pick_site(rng, sys)
    s_new = propose_state(rng, sys, i)
    accept!(alg, delta_energy(sys, i, s_new)) && modify!(sys, i, s_new)
end
# MCXSpins wraps the body as spin_flip!(sys, alg).  MetropolisAlgorithm(rng; β) is removed
# by rule 8; MetropolisAlgorithm(rng, ens) stays as the balance alias.
```

### Glauber — one slot differs

```julia
alg = MetropolisHastingsAlgorithm(rng, Linear(:E, -β), GlauberBalance())
```

### Heat bath — candidate selection

```julia
alg = CandidateSelectionAlgorithm(rng, Linear(:E, -β), ConditionalWeights())
spin_flip!(sys, alg)        # draws s_i from its conditional; no accept step
# alias: HeatBathAlgorithm(rng, ens)   ·   Suwa–Todo: swap in SuwaTodo() (not built)
```

### Bayesian posterior

```julia
alg  = MetropolisHastingsAlgorithm(rng, Func(:θ, logposterior), MetropolisBalance())
step = AdaptiveStep(Δ0; target = 0.44)
θ′   = θ + step_size(step) * randn(rng)
acc  = accept!(alg, θ => θ′); adapt!(step, acc); acc && (θ = θ′)
```

### Multicanonical — iterative weights

The acceptance carries no β: `logR = W(E_new) - W(E_old)`, two O(1) lookups in the term's
delta rule. Outside the binned range the boundary gives `-Inf`, so the window is enforced
by the binning, not by the proposal.

```julia
bins = BinnedObject(E_min:ΔE_bin:E_max, 0.0; boundary = NegInfBoundary())
ens  = Multicanonical(Binned(:E, bins))                # weights in the term, histogram in the scheme
alg  = MetropolisHastingsAlgorithm(rng, ens, MetropolisBalance())
```

The sweep — identical to the Metropolis template except for the payload, since the term is
nonlinear and needs both endpoints:

```julia
function sweep!(sys, alg, n_sweeps)                    # = MCXSpins' spin_flip! loop
    for _ in 1:n_sweeps, _ in 1:nsites(sys)
        i     = pick_site(alg.rng, nsites(sys))
        s_new = propose_state(alg.rng, sys, i)
        δs    = delta_sys(sys, i, s_new)
        ΔE    = delta_energy(sys, i, s_new, δs)
        E     = energy(sys)                            # the system owns the absolute coordinate
        accept!(alg, E => E + ΔE) && modify!(sys, i, s_new, δs)
    end
end
```

Visit recording needs no call from the system: the algorithm holds both endpoints and the
decision, so it records the resulting coordinate (accepted → new, rejected → old) into the
scheme's histogram. Refinement alternates relaxation and accumulation:

```julia
for it in 1:n_iter
    sweep!(sys, alg, n_therm); reset!(alg)             # relax under current W, clear histogram
    sweep!(sys, alg, n_prod)                           # accumulate H(E)
    update_logweight!(ens; mode = :simple)             # W(E) -= ln H(E)   (Berg–Neuhaus)
end
```

Production with frozen weights is where splitting adaptation from weights pays off — drop
the scheme and keep the term, so nothing records and nothing adapts:

```julia
prod = MetropolisHastingsAlgorithm(rng, weights(ens), MetropolisBalance())   # bare Binned term
sweep!(sys, prod, n_prod)
reweight(Es, weights(ens), Linear(:E, -β))             # back to canonical at any β
```

This replaces `MulticanonicalAlgorithm(rng, E_bins)`, which bundles weights, histogram,
`logf` and smoothing in one ensemble. MCXSpins' `_accept_delta!` **stays** — its branch on
linearity is a compile-time constant, so it is free, and it is what guarantees the Ising
path never pays for the pair form (§6.1). Only its predicate changes: `linear_logweight`
becomes structural, derived from the terms.

### Wang–Landau — on-the-fly weights

```julia
ens = WangLandau(Binned(:E, E_bins); logf = 1.0)
alg = MetropolisHastingsAlgorithm(rng, ens, MetropolisBalance())
for it in 1:n_iters
    for _ in 1:max_checks
        sweep!(sys, alg, n); isflat(alg) && break
    end
    update_logweight!(ens)                             # shrink logf
    it < n_iters && reset!(alg)
end
```

### Composite ensemble — Blume–Capel, canonical pairs + multicanonical crystal field

```julia
ens = Linear(:E_pair, -β) + Multicanonical(Binned(:M2, 0:1:nsites(sys)))
accept!(alg, (E_pair = ΔE, M2 = M2 => M2 + ΔM2))
# replaces the hand-written CustomEnsemble and its tuple-position protocol
```

### Derived coordinate — multicanonical on an Ornstein–Uhlenbeck endpoint

```julia
ens = Multicanonical(Binned(:x_end, x_min:dx:x_max))
propose_increment!(sys)
accepted_under_prior(sys) || revert!(sys)
accept!(alg, x_end_old => x_end_new) || revert!(sys)
```

### Grand canonical (target form, §10.4 — not built)

```julia
ens = GrandCanonical(; β, μ, V)                        # Linear(:E) + Linear(:N) + LogFactorial(:N)
accept!(alg, (E = ΔE, N = N => N + 1))
```

### Kinetic — model-given rates (Gillespie)

```julia
MonteCarloX.event_source(sys) = sys.rates
MonteCarloX.modify!(sys, event, t) = ...               # fire the event, update rates in place
alg = Gillespie(rng)
advance!(alg, sys, T; observe! = (sys, event, t) -> measure!(meas, sys, t))
# no ensemble, no balance (§5.3) — same shape for the contact process (SiteEvents)
```

### Kinetic — balance-induced rates (n-fold way)

```julia
src = SiteEvents(sys, NFoldRates(Linear(:E, -β); balance = MetropolisBalance()))
alg = Gillespie(rng)
advance!(alg, sys, T)
# equilibrium: rates = ensemble × balance, so this targets the same π as the Metropolis
# template, rejection-free.  The NFoldRates(; β) keyword form is removed by rule 8.
```

### Kinetic — time-dependent rate (thinning)

```julia
λ_max = λ0 + excitation                                # bound on [t, t+Δ]
t    += next_time(rng, s -> λ0 + excitation * exp(-s / τ), λ_max)
```

### Population — replica exchange

```julia
algs = [MetropolisHastingsAlgorithm(Xoshiro(seed + i), Linear(:E, -βs[i]), MetropolisBalance())
        for i in eachindex(βs)]
pop  = Population(backend, algs)
for exch in 1:n_exchanges
    with_parallel(pop) do i, alg
        sweep!(systems[i], alg, nsweeps)
    end
    exchange!(pop, energies)                           # collective op, ensembles swap
end
# today: update!(pt, energies).  ParallelTempering(βs; …) is under review (§5.5).
```

MPI: one replica per rank, so the member is a single algorithm and the index disappears.
Only scalars cross the wire.

```julia
backend = init(:MPI)
r       = rank(backend)
pop     = Population(backend, MetropolisHastingsAlgorithm(Xoshiro(seed + r),
                                  Linear(:E, -βs[r + 1]), MetropolisBalance()))
alg     = algorithm(pop)                               # no index under MPI
for exch in 1:n_exchanges
    sweep!(sys, alg, nsweeps)
    exchange!(pop, energy(sys))                        # rank-local scalar
end
on_root(pop) do; println(acceptance_rates(pop)); end
```

### Population — replica-exchange Wang–Landau

One window per member, each a `WangLandau` scheme over its own energy range; the exchange
is the ordinary one. The `-Inf` boundary confines each replica to its window, so no extra
constraint machinery is needed.

```julia
wins = windows((-2.0, 2.0), n_wins; overlap = 0.75)    # helper, to be provided
algs = [MetropolisHastingsAlgorithm(Xoshiro(seed + r),
            WangLandau(Binned(:E, snap(wins[r], L); boundary = NegInfBoundary())))
        for r in eachindex(wins)]
pop  = Population(ThreadsBackend(n_wins), algs)

for it in 1:n_iters
    while !all_flat(pop)                               # per-member flatness check
        with_parallel(pop) do r, alg
            sweep!(systems[r], alg, hcheck_interval)
            energies[r] = energy(systems[r])
        end
        exchange!(pop, energies)
    end
    with_parallel(pop) do r, alg
        update_logweight!(ensemble(alg)); it < n_iters && reset!(alg)
    end
end
logdos = merge_windows(pop)                            # stitches the per-window curves
```

**The trap this hides** (and why `merge_windows(pop)` belongs in the package): exchange
swaps *ensembles*, so after the run member `r` no longer holds window `r`. Any stitching
must re-sort members by their own energy bounds first, or adjacent-window merging silently
operates on the wrong pairs and truncates the result. `sunny_rewl.jl` hand-rolls
`get_windows`, `window_ensemble`, `seed_window!`, `merge_logdos` and `merge_windows` —
about 90 lines — and its own comment asks for exactly these three helpers in core:
`windows`, `all_flat`, `merge_windows`.

### Population — parallel multicanonical

```julia
pop = Population(backend, [MetropolisHastingsAlgorithm(Xoshiro(seed + i),
                           Multicanonical(Binned(:E, E_bins))) for i in 1:nchains])
with_parallel(pop) do i, alg
    sweep!(systems[i], alg, n)
end
merge_histograms!(pop)                                 # members → root
on_root(pop) do i
    update_logweight!(ensemble(algorithm(pop, i)); mode = :simple)
end
distribute_logweight!(pop)                             # root → members
# today: ParallelMulticanonical(backend, algs), same two collectives
```

MPI: one chain per rank, no index, otherwise identical.

```julia
backend = init(:MPI)
pop = Population(backend, MetropolisHastingsAlgorithm(Xoshiro(1000 + rank(backend)),
                              Multicanonical(Binned(:E, E_bins))))
alg = algorithm(pop)
for it in 1:n_iter
    sweep!(sys, alg, n_therm); reset!(alg)
    sweep!(sys, alg, n_prod)
    merge_histograms!(pop)
    on_root(pop) do; update_logweight!(ensemble(alg); mode = :simple); end
    distribute_logweight!(pop)
end
```

**`merge!` or `merge_histograms!`?** Keep the specific verb. A generic `merge!(pop)` is
wrong twice over: the existing `Base.merge!` extension is already a live defect (§5.4), and
"merge everything mergeable" has no single meaning —

- The thing legitimately combined is the adaptation scheme's state: a histogram for
  muca/WL, a transition matrix for TMMC, a bias accumulator for metadynamics. One hook per
  scheme (`merge_state!(dst, src)`) covers all of them without a new collective name.
- Counters must stay out. `steps`/`accepted` want a *query* (`acceptance_rate(pop)`), not a
  mutation: pooling them destroys the per-chain diagnostic that shows chain 3 is stuck.
- Log-weights must never be merged — they travel the other way, and summing them is a
  correctness bug. A verb that merges "everything" makes that bug the default.

### Population — independent chains (R̂)

```julia
pop = Population(backend, [MetropolisAlgorithm(Xoshiro(seed + i), ens) for i in 1:nchains])
with_parallel(pop) do i, alg
    sweep!(systems[i], alg, n); xs[i, :] = trace
end
rhat(xs)
```

## 8. Templates for what is not built yet

The real test of the vocabulary: everything below is written in the target notation, and
each one names the primitive it would need. Three findings first, because they recur:

- **Two methods read a parameter *out of* the ensemble** (cluster bond probability,
  event-chain collision time) rather than evaluating it. That needs an accessor —
  `slope(ens, :E)` — gated on linearity. It does not exist today and `assert_linear` is
  only half of it.
- **Two methods reparameterize the ensemble every iteration** (population annealing,
  nested sampling). This is where §6.3's "parameters are captured by value" bites: terms
  must be cheaply rebuildable or mutable without changing type, or every schedule step
  triggers recompilation.
- **`select!` and `resample!` are the only genuinely new primitives.** Everything else
  composes from what §7 already uses.

### Suwa–Todo

```julia
alg = CandidateSelectionAlgorithm(rng, Linear(:E, -β), SuwaTodo())
for _ in 1:nsites(sys)
    i = pick_site(alg.rng, nsites(sys))
    j = select!(alg, candidate_energies(sys, i))       # ΔE to every local state
    j === nothing || modify!(sys, i, j)                # no accept/reject anywhere
end
# heat bath is the same loop with ConditionalWeights(); reversible(SuwaTodo()) == false
```
Needs: `select!` (§10, test 2) and a system-side `candidate_energies(sys, i)` over
`local_states`.

### Cluster updates (Wolff / Swendsen–Wang)

```julia
ens = Linear(:E, -β)
p   = 1 - exp(2 * slope(ens, :E) * J)                  # bond probability from the ensemble
cluster = grow_cluster!(sys, rng, pick_site(rng, nsites(sys)), p)
flip!(sys, cluster)                                    # accepted with probability 1
```
Needs: `slope(ens, :E)`, gated on `islinear`. Note there is no `accept!` and no balance
member — the construction *is* the balance. Nonlinear ensembles are excluded by
construction, which is what `assert_linear_ensemble` already guards.

### HMC / NUTS — borrowed, not built

```julia
ℓ     = LogDensityProblem(Func(:θ, logposterior))        # existing LogDensityProblemsExt
chain = AdvancedHMC.sample(ℓ, NUTS(0.8), n)            # AbstractMCMC drives it
```
If MCX drives instead, it only applies the balance to a caller-assembled ratio:
```julia
accept_logratio!(alg, H_old - H_new)                   # leapfrog lives in the system
```

### Population annealing

```julia
pop   = Population(backend, [MetropolisHastingsAlgorithm(Xoshiro(seed + i),
                                 Linear(:E, -βs[1]), MetropolisBalance()) for i in 1:nwalkers])
logw  = zeros(nwalkers)
logZ  = 0.0
for k in 2:length(βs)
    logw .+= (βs[k-1] - βs[k]) .* energies             # incremental importance weight
    logZ  += log_mean_exp(logw)
    if ess(logw) < 0.5 * nwalkers
        resample!(pop, logw)                           # ancestors + copy_state!; logw .= 0
    end
    set_parameter!(pop, :E, -βs[k])                    # reparameterize every member
    with_parallel(pop) do i, alg
        sweep!(systems[i], alg, nsweeps)
    end
end
```
Needs: `resample!(pop, logw)` (multinomial/systematic/residual `ancestors`, survivors
staying in place), `copy_state!` on systems including interaction caches, and
`set_parameter!` preserving the ensemble type. `ess` and the incremental weight already
exist as estimators.

### SMC sampler

The same loop with a general target sequence instead of a β-ladder — population annealing
is the special case where the sequence is `Linear(:E, -βₖ)`:

```julia
logw .+= logweight.(ens[k], xs) .- logweight.(ens[k-1], xs)
```
Needs nothing beyond population annealing, which is the argument for building that first.

### Nested sampling

```julia
algs = [MetropolisHastingsAlgorithm(Xoshiro(seed + i),
            Func(:θ, logprior) + Window(:logL, logL_min, Inf)) for i in 1:nlive]
pop  = Population(backend, algs)
for it in 1:n_iter
    worst    = argmin(logLs)
    logZ     = log_add(logZ, logLs[worst] + log_shrinkage(it, nlive))
    logL_min = logLs[worst]
    set_parameter!(pop, :logL, logL_min)               # raise the hard threshold
    sweep!(systems[worst], algs[worst], nsweeps)       # resample under the constraint
end
```
This **settles the `Window` question** (§12): `Window` earns its place in the weight layer. Muca
gets windowing free from the binning's `-Inf` boundary, but nested sampling needs a moving
threshold on a *derived* observable with no binning at all — that is a weight, not a
proposal constraint.

### Metadynamics and TMMC

```julia
ens = Linear(:E, -β) + Metadynamics(Binned(:s, s_bins); height, width)
ens = TMMC(Binned(:E, E_bins))                         # needs record_transition!
```
Needs: one more adaptation scheme each, and for TMMC a second hook
(`record_transition!`) beside `record_visit!`. Both merge through the same per-scheme hook
as muca (§7).

### Event-chain MC

```julia
while t < T
    i, ℓ = pick_particle(rng, sys), event_length(rng)
    move_until_collision!(sys, i, ℓ, slope(ens, :E))   # lifted: momentum passes on
end
```
Continuous time, rejection-free, non-reversible, but it *does* target π — so it keeps the
ensemble and drops the balance member, reading the ensemble's slope to get collision times.
Same accessor as the cluster template.

## 9. Out of scope, on purpose

SDE/MD integrators (meeting point: HMC/Langevin proposals) · variable population size (DMC
branching) · signed/complex weights · a Bayesian modelling DSL (borrow `LogDensityProblems`
+ `AbstractMCMC`).

## 10. Stress tests

Each breaks a different hidden assumption. Sketches are the shape, not the specification —
the call site is enough to see it break. **To be designed next.**

**1. Pseudo-marginal MH** — the weight is a noisy estimate, so it travels with the state.

```julia
logp = estimate_loglik(rng, θ, M)                  # noisy, not recomputable
θ_new, logp_new = propose(rng, θ), estimate_loglik(rng, θ_new, M)
accept_logratio!(alg, logp_new - logp) && (θ, logp = θ_new, logp_new)
```
→ `accept_logratio!` covers it; the ensemble slot degenerates to a pass-through.

**2. Suwa–Todo** — must read like heat bath, differing only in the balance member.

```julia
alg = CandidateSelectionAlgorithm(rng, Boltzmann(β), SuwaTodo())  # vs ConditionalWeights()
j = select!(alg, candidate_energies(sys, i))       # weights over targets → index
set_state!(sys, i, j)                              # no accept/reject anywhere
```
→ `select!` is the second primitive beside `accept!`. Open: does it take energies or
log-weights, and who owns the candidate buffer.

**3. Time-dependent rate** — breaks "rates constant between events".

```julia
λ_max = bound_on(rate, t, t + Δ)                   # thinning
t += randexp(rng) / λ_max
rand(rng) * λ_max < rate(sys, t) || continue       # reject the candidate event
```
→ no ensemble, no balance. Tests the kMC vocabulary when `total_rate` is not piecewise
constant.

**4. Grand-canonical insert/delete.** `V/(N+1)` is not a Jacobian — it is the `N!` in the
weight. With `ln w = -βE + N ln(zV) - ln N!`, insertion gives
`Δ ln w = -βΔE + ln(zV) - ln(N+1)`, exactly the textbook `min(1, zV/(N+1)·e^{-βΔE})`:

```julia
alg = MetropolisAlgorithm(rng, GrandCanonical(; β, μ, V))
accept!(alg, (E = ΔE, N = N => N + 1))             # payload, §6.1; no correction
```
→ the design gets simpler twice over: `correction` had been compensating for a missing term
in the weight, and the payload's delta rule avoids evaluating `-ln N!` absolutely
(173 → 11 ns). `correction` keeps its real job (biased insertion, CBMC, true RJMCMC
Jacobians). Open questions move to the system side: insert/delete support, caches
surviving a size change.

## 11. Staging

| Stage | Content | Breaks API |
|-------|---------|------------|
| **0** | Freeze axes, names, taxonomy, docs tree; rewrite overview pages | no |
| **1** | Terms + structural linearity; drop the `linear=` flag (≈ the prototype) | yes |
| **2** | Named observables; `NamedTuple` coordinates; retire the energy-only path | yes |
| **3** | Split adaptation from weights (`Binned` + scheme; visit/transition hooks) | yes |
| **4** | `Population` + collective ops; population annealing; retire `ParallelMulticanonical` | yes |

Stage 0 is the whole documentation branch; stages 1–4 are separate branches in order.

## 12. Open

Settled 2026-11-30: the five names · `Population` (over `Replicas`/`Parallel`/`Chains`) ·
`Binned` (over `Tabulated`) · balance splits by interface · the grand-canonical `N!` lives
in the weight · the `accept!` payload, with no state in the algorithm (§6.1). A
`Population` is already localpart-shaped (`ParallelChains`: a vector under Threads, one
rank-local algorithm under MPI, `algorithm(pc,i)` uniform) — the parked `replicate`/`gather`
design is this shape, so that is no longer a decision.

Also settled by writing §8: `Window` stays in the weight layer (nested sampling needs a
moving threshold on a derived observable, where no binning boundary can help), and
`merge_histograms!` keeps its specific name, generalized through a per-scheme hook (§7).

1. Name for the candidate-selection driver (§5.2).
2. Docs nav: kMC inside MCMC (as §3) or a top-level class as today?
3. Should `ReplicaExchange` stop being `<: AbstractAlgorithm` (§3)?
4. Three helpers §8 asks for in core: `slope(ens, :E)` (cluster bonds, event-chain),
   `set_parameter!(pop, …)` type-preserving (population annealing, nested sampling), and
   REWL's `windows` / `all_flat` / `merge_windows` (§7).

Parked: `@ensemble` (§6.3) — build the term layer first.

## 13. Example pass

Working log: what each existing example needs. Grows one example at a time.

### 1. `examples/mcmc/mcmc_Ising2D.jl` — Metropolis · heat bath · Glauber

**Loop bodies and `accept!` calls: unchanged.** Every ensemble here is linear, so
`accept!(alg, ΔE)` stays verbatim and the measured 1.003× applies. Only construction lines
move:

```julia
alg_bench = MetropolisAlgorithm(Xoshiro(seed), Boltzmann(β))        # was: (rng; β=β)
res_meta  = run_chain!(sys_meta, MetropolisAlgorithm(Xoshiro(seed), Boltzmann(β)))
res_hb    = run_chain!(sys_hb,   HeatBathAlgorithm(Xoshiro(seed),  Boltzmann(β)))
res_gla   = run_chain!(sys_gla,  GlauberAlgorithm(Xoshiro(seed),   Boltzmann(β)))
```

**This example gets pedagogically better, not just more verbose.** With the ensemble
explicit, the three-way comparison shows what actually differs: Metropolis and Glauber are
the *same ensemble with a different balance*, while heat bath is a *different driver*
(candidate selection). Under the old sugar all three read as unrelated algorithm names. The
example's own prose — "Glauber uses the same acceptance probability as heat bath and is
equivalent for spin-½" — becomes the demonstration of §5.2 rather than a remark.

**`TableMetropolis` exposes two real library gaps.** The example's custom algorithm
precomputes `exp(-4β)`, `exp(-8β)` and subtypes `AbstractMarkovChainMonteCarlo` with no
ensemble field:

1. `ensemble(alg)` is defined on that abstract type as `getfield(alg, :ensemble)`, so the
   subtype silently violates the contract — it only works because nothing calls it. It
   *does* target a Boltzmann π; it has merely fused ensemble and balance into two numbers.
   Fix, and it is nearly free: carry `Boltzmann(β)` as a field and keep the table as a
   derived cache. Then `reweight`, replica exchange and flat-histogram all still work with
   it, and rule 8 holds for user code too, not just ours.
2. It must re-implement `spin_flip!` only because MCXSpins types the generic method to the
   concrete `MetropolisHastingsAlgorithm`. Retyping it to the pairwise-driver abstract type
   lets any custom driver reuse the hook chain and deletes ~8 lines from the example.
   (`HeatBathAlgorithm` already has its own method; under §5.2 that becomes the
   candidate-selection driver's method.)

**Minor:** `run_chain!` guards with `hasmethod(reset!, Tuple{typeof(alg)})`. Every driver
has counters, so `reset!` should be universal and the guard can go — including for the
candidate-selection driver, where it resets `steps` only (no `accepted`).

### 2. `examples/mcmc/glauber_nonreciprocal_Ising2D.jl` — vision-cone Ising

**This example falsifies the §1 claim "equilibrium ⟺ a balance slot exists."** The model
has `J_ij ≠ J_ji`, so there is no Hamiltonian and no π — it is *defined* by its Glauber
update. Yet it carries an ensemble and a balance and runs through the ordinary
`spin_flip!`/`accept!` path, because `delta_energy` returns a well-defined **local** rule.
The missing condition is integrability: equilibrium needs the payload coordinate to be the
difference of a *state function*. §5.3 now has a row for this case, and it is the one that
cannot be detected from the algorithm side at all.

**`Boltzmann(β)` is the wrong sugar here** — there is no Boltzmann distribution to name.
The example should read `GlauberAlgorithm(Xoshiro(seed), Linear(:E, -1/T))`, with the
structural name stating exactly what is true: a weight linear in the local energy. This is
a third argument for rule 8 — the sugar would have hidden a false physical claim, not just
a construction.

**The guards already exist and are load-bearing.** `energy(::VisionConeInteraction)` throws
("no Hamiltonian, cache-free") and `symmetry(t) = AsymmetricCoupling()` is already the
trait. So multicanonical on `:E`, replica exchange over β, and anything else needing a
global weight fails loudly at `energy(sys)` — no new trait required. What is *not* guarded
is post-hoc `reweight` of recorded data to another β: that is silently meaningless here,
and only the docs can say so.

**Otherwise unchanged:** linear ensemble, so `accept!(alg, ΔE)` and the sweep stay verbatim.
