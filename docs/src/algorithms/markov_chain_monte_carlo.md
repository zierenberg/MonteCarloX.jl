# Markov-chain Monte Carlo

An MCMC update depends on the current state. The model proposes and applies changes;
MonteCarloX makes the sampling decision. Two interfaces describe the decision:

| Interface | Decision | Example |
|---|---|---|
| `accept!` | Accept or reject one proposal | Metropolis–Hastings |
| `select!` | Draw one candidate | Gibbs and heat bath |

[`Gillespie`](@ref) also represents a Markov process, but selects events in continuous
time; see [Kinetic Monte Carlo](kinetic_monte_carlo.md).

## Accept

For a symmetric proposal, `accept!` compares target log-weights. Pass `old => new` for an
arbitrary log-weight, or a difference alone when the weight is linear:

```julia
using Random, MonteCarloX

function metropolis_chain(n = 10_000)
    rng = Xoshiro(42)
    sampler = MetropolisSampler(rng, x -> -x^2 / 2)
    x = 0.0
    chain = Float64[]
    for _ in 1:n
        proposed = x + randn(rng)
        accept!(sampler, x => proposed) && (x = proposed)
        push!(chain, x)  # record the current state even after rejection
    end
    return chain
end
```

For asymmetric proposals, supply `correction = log(q(old | new) / q(new | old))`.
[`MetropolisBalance`](@ref) and [`GlauberBalance`](@ref) turn the log-ratio into
different acceptance probabilities. Balance alone does not ensure convergence: the
proposal and its correction must also be appropriate for the target.

For a physical model, `MCXSpins` packages the proposal, energy difference and
accepted update. Here one call attempts one spin flip:

```@example mcmc_ising
using Random, MonteCarloX, MCXSpins

sys = IsingSystem([32, 32]; J = 1)
init!(sys, :random; rng = Xoshiro(1))
sampler = MetropolisSampler(Xoshiro(2), BoltzmannEnsemble(β = 0.44))
for _ in 1:10_000
    spin_flip!(sys, sampler)
end
acceptance_rate(sampler)
```

This is a starting point for building a model package, not an equilibrated run.
See the [Ising application](../generated/mcmc_Ising2D.md).

## Select

Gibbs draws a coordinate from its conditional given the rest of the state. The conditional
can return a sampleable distribution or `(states = ..., logweight = ...)`:

```julia
using Random, Distributions, MonteCarloX

function gibbs_chain(n = 10_000; ρ = 0.8)
    rng = Xoshiro(42)
    conditional(x, i) = Normal(ρ * (i == 1 ? x[2] : x[1]), sqrt(1 - ρ^2))
    sampler = GibbsSampler(rng, conditional)
    x = zeros(2)
    chain = Vector{Float64}[]
    for _ in 1:n
        i = rand(rng, 1:2)
        x[i] = select!(sampler, x, i)
        push!(chain, copy(x))
    end
    return chain
end
```

Each iteration updates one coordinate, not a sweep. For a discrete local system,
[`HeatBathConditional`](@ref) builds the conditional from a linear log-weight and local
observable changes. With the Ising system above, switch the sampler without
changing the model's update:

```@example mcmc_ising
heatbath = HeatBathSampler(Xoshiro(3), BoltzmannEnsemble(β = 0.44))
for _ in 1:10_000
    spin_flip!(sys, heatbath)
end
steps(heatbath)
```

## Combining components

The same accept sampler can use a fixed or adaptive [log-weight](logweight.md).
[Populations](population_monte_carlo.md) coordinate several samplers. For familiar
algorithm names and complete applications, see the [catalogue](catalogue.md).

## API reference

```@docs
AbstractMarkovChainSampler
MetropolisHastingsSampler
MetropolisSampler
HeatBathSampler
GlauberSampler
BalanceFunction
MetropolisBalance
GlauberBalance
acceptance_probability
MonteCarloX.transition_rate
balance
accept!
accept_logratio!
logweight(sampler::AbstractSampler)
logweight(sampler::AbstractSampler, obs::Symbol)
acceptance_rate
reset!(sampler::AbstractMarkovChainSampler)
steps
```
