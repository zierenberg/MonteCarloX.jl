```@meta
CurrentModule = MonteCarloX
```

# Targets

The target is the statistical or kinetic law realized by an algorithm. It is combined with a
sampler and remains independent of the model type. Targets may be log-weights, proposal–target
pairs, conditionals, or event rates.

## Log-weights

A log-weight scores a configuration up to an additive constant. Samplers use differences of
log-weights, so the normalization is unnecessary.

## Arbitrary log-weight function

Pass a callable returning a real **log-weight**, not a probability density. Use
`-Inf` for forbidden states; the initial state must have finite weight. For a
nonlinear weight, supply the old and proposed values:

```@example weights
using Random, MonteCarloX, StatsBase

logtarget(x) = -x^2 / 2
sampler = MetropolisSampler(Xoshiro(42), logtarget)
accept!(sampler, 0.0 => 1.0)
```

`FunctionLogWeight` names the observable, allowing the same decision to use a
named tuple:

```@example weights
lw = FunctionLogWeight(:x, logtarget)
sampler_named = MetropolisSampler(Xoshiro(42), lw)
accept!(sampler_named, (x = 0.0 => 1.0,))
```

Add log-weights with `+`; for multiple observables pass a named tuple to `accept!`.
A bare difference is sufficient only when every term on that observable is linear.
See [Samplers](samplers.md#Accept) for the accepted input forms.

## Physical ensembles

| Ensemble | Construction | Log-weight |
|---|---|---|
| Canonical | `BoltzmannEnsemble(; β)` | ``-\beta E`` |
| Microcanonical | `MicrocanonicalEnsemble([obs]; center, halfwidth)` | Zero inside the observable shell, `-Inf` outside |
| Grand canonical | `GrandCanonicalEnsemble(; β, μ)` | ``-\beta E + \beta\mu N`` |

### Canonical / Boltzmann

Supply `β` (or `beta`) or `T`, in units with ``k_\mathrm{B}=1``. The observable
defaults to `:E`; an optional first argument changes its name.

```@example weights
canonical = BoltzmannEnsemble(β = 0.4)
logweight(canonical, 5.0) # -2.0
```

### Microcanonical

The observable shell is `center ± halfwidth`. The observable defaults to `:E`, or may be passed
explicitly as the first argument:

```@example weights
shell = MicrocanonicalEnsemble(center = 0.0, halfwidth = 2.0)
(inside = logweight(shell, 1.0), outside = logweight(shell, 3.0))
magnetic_shell = MicrocanonicalEnsemble(:M; center = 0.0, halfwidth = 2.0)
```

### Grand canonical

The energy and particle-number terms use `:E` and `:N`. The ensemble supplies
only ``-\beta E+\beta\mu N``; the state-space measure and the update determine
any additional factors. For example, with equal insertion/deletion attempt
probabilities, uniform insertion in volume ``V``, and uniform deletion among
particles, insertion contributes ``\log V-\log(N+1)`` to the acceptance
log-ratio. Other conventions can place the factorial in the target measure
instead; do not count it twice.

```@example weights
grand = GrandCanonicalEnsemble(β = 0.4, μ = 1.0)
sampler_grand = MetropolisSampler(Xoshiro(43), grand)
V, N, ΔE = 2.0, 3, 1.0
accept!(sampler_grand, (E = ΔE, N = 1); correction = log(V) - log(N + 1))
```

## Adaptive log-weights

An adaptive ensemble combines a binned log-weight, a visit histogram, and an
update protocol. It may be the whole target or an added bias. Adaptation changes
the sampled distribution; freeze the learned log-weight for production and reweight to recover
the original target.

| Ensemble | Construction | Update |
|---|---|---|
| Multicanonical | `MulticanonicalEnsemble(bins)` | Batch histogram update |
| Wang–Landau | `WangLandauEnsemble(bins; logf)` | Per visit; reduce `logf` between iterations |
| SAMC | `SAMCEnsemble(bins; t0, ζ)` | Per visit with decreasing gain |

The following examples use a symmetric random walk. Every attempt records the
resulting position, including after rejection.

```@example weights
function walk(sampler, x, n)
    for _ in 1:n
        proposed = x + 0.2 * randn(sampler.rng)
        accept!(sampler, x => proposed) && (x = proposed)
    end
    return x
end
bins = -2.0:0.1:2.0
nothing # hide
```

### [Multicanonical ensemble](@id multicanonical-ensemble)

The weight stays fixed during each iteration. `adapt!` uses the recorded
histogram; `:simple` subtracts the logarithm of each nonzero count. The alternative
`:recursive` accumulates statistics for adjacent-bin weight differences.

```@example weights
muca = MulticanonicalEnsemble(bins)
set_values!(muca, x -> -0.4 * x)
extend!(muca, :low;  anchor = -1.0, slope = 0.0)
extend!(muca, :high; anchor = 1.0, slope = 0.0)
sampler_muca = MetropolisSampler(Xoshiro(44), muca)
x = walk(sampler_muca, 0.0, 10_000)
counts = Histogram(muca).weights
adapt!(muca; mode = :simple)
reset!(muca)
```

Here `set_values!` initializes the **entire** log-weight with a Boltzmann-shaped
log-weight; `extend!` writes linear tails within the existing bins, preserving
the anchor value. It does not add bins. `centers`, `values`, and
`sampled` inspect the log-weight and what was reached; `smooth!` smooths its slopes.
`flatness` measures how even the counts are over the bins the target allows — the finite
entries returned by `indomain`, or over a `domain` you pass. Empty bins count, so
`:mean_over_min` gives `Inf` until every allowed bin has been reached. A model with gaps in
its spectrum sets those bins to `-Inf` and they drop out on their own.
Repeat sampling and updating until suitably converged. The example is one
iteration, not a convergence test. See the [complete example](catalogue/multicanonical.md).

With `MCXSpins`, the same ensemble learns weights as the Ising model proposes
spin flips. This is one short iteration:

```@example weights
using MCXSpins

ising = IsingSystem([8, 8]; J = 1)
init!(ising, :random; rng = Xoshiro(48))
ising_muca = MulticanonicalEnsemble(-128:4:128)
ising_alg = MetropolisSampler(Xoshiro(49), ising_muca)
for _ in 1:10_000
    spin_flip!(ising, ising_alg)
end
adapt!(ising_muca)
```

See the [full Ising multicanonical application](../generated/muca_Ising2D.md)
for repeated iterations and measurements.

### Wang–Landau ensemble

Each visit decreases the sampled bin's log-weight by `gain(wl) = log(f)`,
where `f` is the Wang–Landau modification factor. After sufficient coverage and
histogram flatness, reduce the gain and reset the histogram:

```@example weights
wl = WangLandauEnsemble(bins; logf = 0.1, boundary = NegInfBoundary())
sampler_wl = MetropolisSampler(Xoshiro(45), wl)
x_wl = walk(sampler_wl, 0.0, 10_000)
counts_wl = Histogram(wl).weights
adapt!(wl) # illustrative iteration; check coverage and flatness first
reset!(wl)
gain(wl)
```

The default boundary is `ErrorBoundary()`; this example explicitly rejects moves
outside the bins. `adapt!` also rebases sampled log-weights by default;
use `rebase = false` to leave them unchanged. See the [complete example](catalogue/wang_landau.md).

### Stochastic approximation Monte Carlo

SAMC updates each sampled bin with a gain that decreases on its own schedule. It
does not need histogram-flatness rounds or `adapt!`.

```@example weights
samc = SAMCEnsemble(bins; t0 = 1000, ζ = 1, boundary = NegInfBoundary())
sampler_samc = MetropolisSampler(Xoshiro(46), samc)
x_samc = walk(sampler_samc, 0.0, 10_000)
gain(samc)
```

### Freezing and helpers

Copy the adaptive term into a nonadaptive log-weight before production. When the adaptive
term was added to a target, retain the target and use the frozen term as its bias.

```@example weights
frozen = BinnedLogWeight(muca)
production = MetropolisSampler(Xoshiro(47), frozen)
```

`reset!` clears visit statistics, not the learned log-weight. Use `reweight` with the
actual production source and desired target to remove the bias.

## Event rates

A kinetic target can be given by rates instead of an equilibrium log-weight. Rate vectors and
time-dependent callbacks are sufficient for small models:

```julia
rates = [0.2, 0.1]
event_time, event = step!(Gillespie(rng), rates)
```

Rates can be intrinsic model dynamics or be induced from a log-weight and balance rule. Event
handlers store and update rates efficiently:

| Handler | Purpose |
|---|---|
| `ListEventRateSimple` | user-managed event/rate list |
| `ListEventRateActiveMask` | event list with active/inactive mask |
| `EventRateTree` | efficient indexed updates and weighted selection |
| `EventQueue` | explicitly scheduled event times |
| `ReactionEvents` | reaction channels with state-dependent propensities |
| `SiteEvents` | local-state events with state-dependent rates |

The lists and tree store rates; the model updates them. `ReactionEvents` and `SiteEvents` can
accept model-owned callbacks and refresh rates after applying an event.

### Reaction events

For reaction channels, provide the number of reactions, a propensity rule, and an event-application
function:

```julia
source = ReactionEvents(
    sys,
    (state, reaction) -> model_specific_propensity(state, reaction);
    n_reactions = 2,
    apply! = model_specific_apply_event!,
)
new_time, reaction = step!(Gillespie(rng), source)
modify!(source, reaction, new_time)
```

### Site events

For local-state transitions, provide candidate states and rate-refresh dependencies:

```julia
source = SiteEvents(
    sys,
    rates;
    n_sites,
    alternatives = model_specific_alternatives,
    affected = model_specific_affected_sites,
    apply! = model_specific_apply_event!,
)
```

The legacy MCXSpins-oriented hook names remain defaults for compatible companion packages.
Models may use callbacks with their own naming throughout. `NFoldRates` combines a linear
log-weight and a balance function with `SiteEvents` to construct rejection-free transition rates.

### Event-handler API

```@docs
AbstractEventHandlerRate
AbstractEventHandlerTime
ListEventRateSimple
ListEventRateActiveMask
EventQueue
SiteEvents
NFoldRates
ReactionEvents
EventRateTree
nreactions
MonteCarloX.total_rate
event_source
observe!
add!
time
set_time!
```

## API reference

### Terms

```@docs
AbstractLogWeight
LinearLogWeight
BinnedLogWeight
BoxLogWeight
FunctionLogWeight
CompositeLogWeight
logweight_terms
obsname
observables
coef
validate
```

### Named ensembles

```@docs
BoltzmannEnsemble
MicrocanonicalEnsemble
GrandCanonicalEnsemble
```

### Sampling weights and adaptation

```@docs
islinear
logweight
logweight(lw::AbstractLogWeight)
AdaptiveLogWeight
isadaptive
record!(lw, x)
record!(lw::AdaptiveLogWeight, x)
merge_statistics!(lw::AdaptiveLogWeight, other::AdaptiveLogWeight)
StatsBase.Histogram(lw::AdaptiveLogWeight)
MonteCarloX.histogram
sampled
indomain
flatness
MulticanonicalEnsemble
WangLandauEnsemble
SAMCEnsemble
set_values!
adapt!(lw::AbstractLogWeight; kwargs...)
adapt!(lw::AdaptiveLogWeight; kwargs...)
reset!(lw::AdaptiveLogWeight)
gain
set_gain!
extend!
smooth!
```
