# Getting started

MonteCarloX provides a Monte Carlo **algorithm**. You provide the **model** and execute the
algorithm on it. The shortest route is:

1. express what should be sampled as a target;
2. choose an independent, Markov-chain, or kinetic sampler;
3. define model-owned proposal, selection, or rate information;
4. apply the sampler's decision to model state;
5. measure and diagnose the result.

## A minimal simulation

This example samples a one-dimensional log-target with acceptance-based MCMC:

```julia
using Random, MonteCarloX

logtarget(x) = -x^2 / 2
propose(rng, x) = x + 0.5 * randn(rng)

function sample_chain(n=10_000)
    rng = Xoshiro(42)
    sampler = MetropolisSampler(rng, logtarget)
    x, samples = 0.0, Float64[]

    for _ in 1:n
        proposed = propose(rng, x)
        accept!(sampler, x => proposed) && (x = proposed)
        push!(samples, x)
    end
    return samples, sampler
end

samples, sampler = sample_chain()
acceptance_rate(sampler)
```

The target is `logtarget`. The sampler owns the Metropolis decision and counters. The simulation
owns the state `x`, the proposal, and the state update. None of these model operations has to use
a MonteCarloX-defined name.

## Target, sampler, model

| Part | Question | Examples |
|---|---|---|
| target | What distribution or process should be realized? | log-weight, conditional, proposal–target pair, event rates |
| sampler | How is randomness converted into samples or decisions? | independent, accept, select, kinetic select |
| model | What is the state and how can it change? | parameter vector, spin system, reaction network, neural population |

A population is optional. It coordinates several target–sampler pairs for methods such as
parallel tempering or parallel multicanonical sampling.

## Choose by the available information

| What you can provide | Start with |
|---|---|
| independent draws from a proposal plus source/target log-densities | `ImportanceSampling` or `RejectionSampling` |
| proposed move plus observable change or old/new values | `MetropolisSampler` or `GlauberSampler` |
| conditional distribution or weighted candidate list | `GibbsSampler` or `HeatBathSampler` |
| event rates and state-dependent event application | `Gillespie` |
| several targets or adaptive walkers that must coordinate | `Population` |

Continue with [Choose an algorithm](choose_algorithm.md) for the decision table,
[Domain routes](domain_examples.md) for application-specific entry points, and
[Bring your own model](build_your_own_system.md) for the implementation boundary.

## First-run checklist

- Start the chain or kinetic process in a valid state.
- Check that the supplied object is a log-weight, not a probability density.
- Record the current state after an MCMC rejection.
- For rejection sampling, use a global envelope bound.
- For kinetic sampling, apply an event only after observing any required waiting interval.
- For a population, explicitly call required collectives on every worker.

Measurements and diagnostics are optional infrastructure; plain vectors and model-owned
functions work too. See [Infrastructure](../infrastructure/index.md) for recording,
[diagnosing](../infrastructure/diagnostics.md), reweighting, and checkpointing a run.
