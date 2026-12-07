# Algorithm Classes

An algorithm is a random number generator, the log-weight it receives, and its counters. You own
the state and the move; the algorithm decides.

```julia
alg = MetropolisAlgorithm(Xoshiro(42), BoltzmannEnsemble(β = 0.44))
#     accept sampler      rng          the weight it receives
```

Algorithms are classified by **how they sample**: `direct`, `reject`, `accept`, `select`. What
they target is a separate object — the same sampler runs with a fixed, learned, windowed or
parameter-indexed weight ([Weights and Ensembles](../getting_started/weights.md)). The rest follows 
from the specific algorithmic subtypes, for instance select branching into continous-time Gillespie
or discrete-time Nfold. In addition, we can build a [`Population`](@ref) for parallel specializations.

## Sampling

| Class | Candidate drawn from | On failure | Samples |
|---|---|---|---|
| **direct** | the target itself | — | independent |
| **reject** | an envelope ``g \ge \pi`` | discarded | independent |
| **accept** | the current sample | current sample recorded again | a chain |
| **select** | all candidates, weighed at once | — | a chain |

`reject` and `accept` compute the same ratio: `reject` discards a failure and needs a dominating
envelope; a failed `accept`, instead, needs to record the current sample again.
`select` cannot fail, but may return the current state — heat bath is *rejectionless*, not
rejection-free. Dropping that one candidate is what buys continuous time: the n-fold way
enumerates every transition of the system rather than one site's states, and charges the stays
to a waiting time instead of spending a step on each. The discrete/continuous pair is therefore
`accept` ↔ n-fold way, not heat bath ↔ Gillespie.

```
AbstractAlgorithm
├─ AbstractDirectSampling                reject
│    └─ RejectionSampling
└─ AbstractMarkovChainMonteCarlo         a chain
     ├─ AbstractAcceptAlgorithm          accept
     │    └─ MetropolisHastingsAlgorithm
     └─ AbstractSelectAlgorithm          select
          ├─ HeatBathAlgorithm               one site's states, staying included
          └─ AbstractKineticMonteCarlo       all transitions, staying becomes Δt
               └─ Gillespie
```

`direct` has no type: `rand` plus [`reweight`](@ref) is the whole API
([Direct and importance sampling](basic_sampling.md)).

| Family | Primitive | Counters |
|---|---|---|
| [`AbstractDirectSampling`](@ref) | [`accept!`](@ref)`(alg, x)` | `steps`, `accepted` |
| [`AbstractAcceptAlgorithm`](@ref) | [`accept!`](@ref)`(alg, Δ)` | `steps`, `accepted` |
| [`AbstractSelectAlgorithm`](@ref) | [`select!`](@ref)`(alg, sys, i)` | `steps` |

The algorithm owns ``\pi``, so a move passes coordinates, never a weight:

```julia
# reject — a candidate drawn from the envelope
accept!(alg, x)

# accept — what the move changes, in whatever form the target can use
accept!(alg, ΔE)                       # a difference — needs a linear log-weight
accept!(alg, E_old => E_new)           # endpoints — any log-weight
accept!(alg, (E = ΔE, M = m => m_new)) # one field per observable the target declares
accept!(alg, ΔE; correction = logq)    # asymmetric proposal: + log[q(x′→x)/q(x→x′)]

# select — the state taken, or `nothing` if the conditional re-drew the current one
select!(alg, sys, i)
```

The pair reads in flow order, where the chain *is* ``\Rightarrow`` where it would *go*. A target
that is not an MCX log-weight at all — a Hamiltonian, say — bypasses the coordinate forms with
[`accept_logratio!`](@ref); see [Metropolis and Glauber](metropolis.md).
[`acceptance_rate`](@ref) is defined for the first two families only: under `reject` it
estimates ``Z_\pi / Z_g``, under `accept` it is a mixing diagnostic.

## Templates

One loop per class. Complete runnable versions, including the generalized-ensemble and
population variants, are in [Algorithm Templates](../getting_started/templates.md).

**direct** — no algorithm; draw, and reweight if the source is not the target.

```julia
xs = rand(rng, q, 10_000)
iw = reweight(xs, q, logp)                  # one log weight per sample
mean(xs, weights(iw))
```

**reject** — draw from the envelope, keep or discard.

```julia
alg = RejectionSampling(rng, logg, logp)    # envelope ≥ target
for _ in 1:n
    x = rand(rng, q)
    accept!(alg, x) && push!(samples, x)
end
```

**accept** — your update proposes, asks, and applies; the algorithm only decides.

```julia
E(x) = (x^2 - 2)^2 / 4

function update!(sys, alg; δ = 0.1)
    x_new = sys.x + δ * randn(alg.rng)
    accept!(alg, E(sys.x) => E(x_new)) && (sys.x = x_new)
end

alg = MetropolisAlgorithm(rng, BoltzmannEnsemble(β = 0.4))
for _ in 1:n
    update!(sys, alg)
end
```

**select** — same shape, but the conditional is drawn instead of a proposal judged.

```julia
function update!(sys, alg, i)
    s = select!(alg, sys, i)
    s === nothing || modify!(sys, i, s)     # nothing = the current state was re-drawn
end

alg = HeatBathAlgorithm(rng, BoltzmannEnsemble(β = 0.4))
for _ in 1:n, i in 1:nsites(sys)
    update!(sys, alg, i)
end
```

Companion packages ship these updates: `spin_flip!(sys, alg)` is exactly this `update!` for
spin systems, dispatching on the family.

**select + waiting time** — [`step!`](@ref) draws both; the event source carries the rates.

```julia
alg = Gillespie(rng)
src = event_source(sys)                     # a rate vector, a handler, or a function of time

while alg.time < t_end
    t, event = step!(alg, src)              # waiting time, then which event fires
    isnothing(event) && break               # source exhausted
    modify!(sys, event, t)
end
```

[`advance!`](@ref)`(alg, sys, t_end)` wraps exactly this loop, calling your `observe!` between
`step!` and `modify!` so observables can be weighted by the elapsed time.

## Balance

A [`BalanceFunction`](@ref) maps the log acceptance-ratio
``\log R = \log[\pi(x')q(x'\!\to\! x)] - \log[\pi(x)q(x\!\to\! x')]`` to a decision:
[`MetropolisBalance`](@ref) ``\min(1, e^{\log R})``, [`GlauberBalance`](@ref)
``\sigma(\log R)``, with detailed balance ``f(\log R)/f(-\log R) = \exp(\log R)``.

Reading the same `f` as a rate ([`transition_rate`](@ref)) instead of a probability
([`acceptance_probability`](@ref)) gives continuous time: the n-fold way is Metropolis read as a
rate, and [`AbstractKineticMonteCarlo`](@ref) is `select` plus a waiting time
``\Delta t \sim \mathrm{Exp}(\sum_i R_i)``.

Where those rates come from is not a property of the algorithm. The n-fold way is
[`Gillespie`](@ref) over [`NFoldRates`](@ref) — balance ∘ log-weight, ledgered by
[`SiteEvents`](@ref) — and the stochastic simulation algorithm is the same `Gillespie` over
rates the model gives. See [Kinetic Monte Carlo](kinetic_monte_carlo.md).

## Choosing

| Goal | Class | Entry point |
|---|---|---|
| Sample a tractable target, or reweight draws from one | direct | `rand`, [`reweight`](@ref) |
| Independent draws from a target you can bound | reject | [`RejectionSampling`](@ref) |
| Equilibrium at fixed temperature, or a fixed posterior | accept | [`MetropolisAlgorithm`](@ref), [`GlauberAlgorithm`](@ref) |
| One coordinate from its exact conditional | select | [`HeatBathAlgorithm`](@ref) |
| Real-time dynamics from model-given rates | select + waiting time | [`Gillespie`](@ref) |
| Equilibrium sampling without rejections | select + waiting time | `Gillespie` over [`NFoldRates`](@ref) |
| Flat histograms across a barrier | accept + learned weight | [Multicanonical](multicanonical.md) |

## API reference

```@docs
AbstractAlgorithm
AbstractDirectSampling
AbstractAcceptAlgorithm
AbstractSelectAlgorithm
select!
accepted
reset!(alg::AbstractDirectSampling)
```

## See also

[Direct and importance sampling](basic_sampling.md) ·
[Markov Chain Monte Carlo](markov_chain_monte_carlo.md) ·
[Metropolis and Glauber](metropolis.md) ·
[Multicanonical](multicanonical.md) ·
[Kinetic Monte Carlo](kinetic_monte_carlo.md) ·
[Population Monte Carlo](population_monte_carlo.md) ·
[Algorithm Templates](../getting_started/templates.md)
