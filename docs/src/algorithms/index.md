# Samplers

A MonteCarloX sampler makes the sampling decision. A target-based Markov-chain sampler combines an
RNG and log-weight with its transition rule and counters. The system state and move belong to the
user.

A sampler is not an algorithm: a named method is a sampler plus a target, sometimes a
[population](population_monte_carlo.md), and the caller's moves. Those combinations are
catalogued in prose, not in types — see the [algorithm catalogue](catalogue.md).

```julia
sampler = MetropolisSampler(Xoshiro(42), BoltzmannEnsemble(β = 0.44))
#     accept sampler      rng          target log-weight (Metropolis balance)
```

The sampling interface divides into independent draws and Markov chains. Within a chain, the
key split is **accept** versus **select**. The target is a separate choice: the same sampler can
use a fixed, learned, windowed, or parameter-indexed weight.

## Sampling

| Class | Drawn from | On failure | Samples |
|---|---|---|---|
| **independent** | proposal | reweighted or discarded | independent |
| **accept** | current state | current state recorded again | a chain |
| **select** | weighted candidates or events | no rejection; heat bath may select the current state | a chain |

Importance sampling keeps and weights each independent proposal. Rejection sampling discards
failed proposals; an accept/reject chain instead stays at its current state.

```text
AbstractSampler
├─ IndependentSampler                     independent draws (importance or rejection)
└─ AbstractMarkovChainSampler             a chain
   ├─ AbstractAcceptSampler               accept
   │  └─ MetropolisHastingsSampler
   └─ AbstractSelectSampler               select
      ├─ GibbsSampler
      ├─ HeatBathSampler
      └─ AbstractKineticSampler           select + waiting time
         └─ Gillespie
```

### Independent draws

Direct draws from a tractable target do not need MonteCarloX. They can still be reweighted
to another target:

```julia
xs = rand(rng, p, n)                         # direct draws from p
iw = reweight(xs, p => p_new)
```

For existing samples, either side of `reweight` may be a log-weight on the recorded
coordinate; the source must describe how the samples were generated.

If the target cannot be sampled directly, draw from a proposal `q` and weight each draw by
`w(x) = p(x)/q(x)`. These weights are not acceptance probabilities. The proposal must cover
the target's support.

`q` must support both drawing and log-density evaluation. The target can be a distribution
or a log-weight; a bare function is interpreted as a **log-weight**, not a density.

```julia
sampler = ImportanceSampling(rng, q => logp)    # logp(x) returns a log-weight
ys, iw = sample!(sampler, n)                     # n proposal draws and weights
ess(iw)                                      # weight concentration, not independence
```

Rejection sampling uses the same ratio, but keeps each proposal with probability `w(x)/M`.
The envelope `M` must bound `w(x)` globally; checking drawn points can detect violations
but cannot prove the bound. Accepted draws are independent target samples.

```julia
sampler = RejectionSampling(rng, q => logp; logM)
xs = sample!(sampler, n)                         # at most n accepted draws
acceptance_rate(sampler)
```

In both cases `sample!` loops over `n` proposal attempts. Importance sampling retains all
draws; rejection sampling may return none. Both constructors create one
[`IndependentSampler`](@ref): the envelope selects rejection mode, no envelope selects
importance mode.
See the [integration example](../generated/integration.md) for estimating π and integrals.

## Markov-Chain Monte Carlo

A Markov chain in MonteCarloX works by separating workload between the system-specific updates that make use of the MonteCarloX internal decision mechanism (accept or select).

### Accept

Propose a change and ask whether to apply it. Choose the payload form that matches what the
move can calculate:

| Call | Use |
|---|---|
| `accept!(sampler, ΔE)` | One linear log-weight; a difference is sufficient |
| `accept!(sampler, E_old => E_new)` | One observable; works for linear or nonlinear weights |
| `accept!(sampler, (E = ΔE, M = M_old => M_new))` | Multiple named observables; delta for linear terms, endpoints otherwise |
| `accept!(sampler, ΔE; correction = logq)` | Add a log proposal-ratio for an asymmetric proposal |
| `accept_logratio!(sampler, logR)` | The caller supplies the complete log acceptance-ratio |

```julia
using Random, MonteCarloX

function sample_chain()
    rng = Xoshiro(42)
    sampler = MetropolisHastingsSampler(rng, x -> -x^2 / 2)
    x = 0.0
    chain = Float64[]
    for _ in 1:10_000
        x_new = x + randn(rng)
        accept!(sampler, x => x_new) && (x = x_new)
        push!(chain, x)                      # record even after rejection
    end
    return chain
end
```

### Select

Gibbs sampling draws a coordinate from its conditional distribution given the current values
of the others. A common interface supports analytic and discrete conditionals:

```julia
sampler = GibbsSampler(rng, conditional)
x[i] = select!(sampler, x, i)               # draw from conditional(x, i)
```

The conditional can be either a conditional distribution that the system samples from with `rand(rng, distribution)` (e.g., Bayesian posterior),
or it is a weighted list of discrete states to choose from (e.g., heat-bath).

For a Bayesian posterior given by a bivariate normal with unit variances and correlation `ρ`:

```julia
using Random, Distributions, MonteCarloX

function gibbs_chain(ρ = 0.8)
    rng = Xoshiro(42)
    conditional(x, i) = Normal(ρ * (i == 1 ? x[2] : x[1]), sqrt(1 - ρ^2))
    sampler = GibbsSampler(rng, conditional)
    x = [0.0, 0.0]
    chain = Vector{Float64}[]
    for _ in 1:10_000
        i = rand(rng, 1:2)
        x[i] = select!(sampler, x, i)
        push!(chain, copy(x))
    end
    return chain
end
```

For heat-bath sampling of a periodic two-dimensional Ising model, the conditional is
discrete. `HeatBathConditional` constructs it from local energy changes:

```julia
using Random, MonteCarloX, MCXSpins

function ising_chain(β = 0.44)
    rng = Xoshiro(42)
    sys = IsingSystem([8, 8])
    conditional = HeatBathConditional(BoltzmannEnsemble(β=β))
    sampler = GibbsSampler(rng, conditional)
    obs = Measurements((E = energy,))
    for _ in 1:10_000
        i = rand(rng, eachindex(sys.spins))
        s_new = select!(sampler, sys, i)
        modify!(sys, i, s_new)
        measure!(obs, sys)
    end
    return obs
end
```

Both loops record after each randomly chosen coordinate, not per sweep. The Bayesian example
copies each state; the Ising example measures energy, including after unchanged selections.
`HeatBathConditional` uses the model's `local_state`, `local_alternatives`, and
`delta_observable` methods; `modify!` updates the system and its observable caches.

[`HeatBathSampler`](@ref) does the same job through a narrower interface: `select!(sampler, sys, i)`
with model-provided local alternatives and a linear log-weight, returning `nothing` when the
conditional re-draws the current value, so the caller can skip the update entirely.
[`GibbsSampler`](@ref) returns the selected value in every case, which is the general form but
costs that skip. `HeatBathSampler` is kept for the inner loop of a local-update simulation until
the general path matches it; prefer `GibbsSampler` for anything else.

### Time and rates

Kinetic Monte Carlo selects an event from its rates and advances the clock by a waiting time,
``\Delta t \sim \mathrm{Exp}(\sum_i R_i)``. `step!` returns the new time and selected event:

```julia
sampler = Gillespie(rng)
times, states = Float64[], []
for _ in 1:n_events
    t, event = step!(sampler, event_source(sys))
    isnothing(event) && break                # no further events
    modify!(sys, event, t)                   # user applies the event
    push!(times, t)
    push!(states, deepcopy(sys))
end
```

The event source supplies the rates. They may come from the model (Gillespie stochastic
simulation) or from a balance rule applied to a target (the n-fold way). Both use the same
event-and-time sampler. Event-time states are not uniformly spaced in time; time averages
must account for the waiting times.

### Balance

A [`BalanceFunction`](@ref) maps the log acceptance-ratio ``\log R`` to a decision.
[`MetropolisBalance`](@ref) uses ``\min(1, e^{\log R})``; [`GlauberBalance`](@ref) uses the
logistic function. Both satisfy detailed balance,
``f(\log R)/f(-\log R) = e^{\log R}``. In continuous time, the same balance rule can define a
transition rate.

## Log-weights

A log-weight defines relative target probabilities; its normalization is unnecessary for
sampling. Canonical sampling uses ``-\beta E``; Bayesian sampling uses a log-posterior. Fixed
or learned weights use the same sampler.

See [Log-weights and ensembles](logweights.md) for fixed and adaptive targets.
Model-given rates need not
define an equilibrium target: a driven process may be stationary without satisfying detailed
balance.

## Populations

A population coordinates multiple samplers for collective operations such as replica exchange.
It is distinct from parallelism: members can run serially, with threads, or across processes.

See [Populations](population_monte_carlo.md) for the concept and an example.

## Choosing

| Goal | Class | Entry point |
|---|---|---|
| Draw independently from a tractable target | direct | `rand` |
| Reweight independent proposal draws | independent | [`ImportanceSampling`](@ref) |
| Independent target draws from a bounded proposal | independent | [`RejectionSampling`](@ref) |
| Evolve a chain with proposed moves | accept | [`MetropolisSampler`](@ref), [`GlauberSampler`](@ref) |
| Resample a coordinate from its conditional | select | [`GibbsSampler`](@ref) |
| ... in a local-update inner loop | select | [`HeatBathSampler`](@ref) |
| Simulate rate-based dynamics in real time | select + waiting time | [`Gillespie`](@ref) |
| Coordinate multiple samplers | population | [`Population`](@ref) |

## API reference

```@docs
AbstractSampler
IndependentSampler
AbstractAcceptSampler
AbstractSelectSampler
GibbsSampler
HeatBathConditional
ImportanceSampling
sample!
select!
accepted
```

## See also

[Direct sampling](direct_sampling.md) ·
[Markov Chain Monte Carlo](markov_chain_monte_carlo.md) ·
[Log-weights](logweights.md) ·
[Populations](population_monte_carlo.md) ·
[Kinetic Monte Carlo](kinetic_monte_carlo.md) ·
[Event handlers](event_handlers.md) ·
[Algorithm catalogue](catalogue.md)
