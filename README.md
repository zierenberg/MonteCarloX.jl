<img src="logo/banner.png" alt="MonteCarloX.jl" width="800" />

[![Docs: dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://zierenberg.github.io/MonteCarloX.jl/dev)
[![CI: core](https://github.com/zierenberg/MonteCarloX.jl/actions/workflows/CI_core.yml/badge.svg)](https://github.com/zierenberg/MonteCarloX.jl/actions/workflows/CI_core.yml)
[![CI: examples](https://github.com/zierenberg/MonteCarloX.jl/actions/workflows/CI_examples.yml/badge.svg)](https://github.com/zierenberg/MonteCarloX.jl/actions/workflows/CI_examples.yml)
[![codecov](https://codecov.io/gh/zierenberg/MonteCarloX.jl/branch/main/graph/badge.svg?token=FUn6qFnsSN)](https://codecov.io/gh/zierenberg/MonteCarloX.jl)

MonteCarloX.jl is a modular Monte Carlo framework in Julia.
Its three core concepts are **targets**, **samplers**, and **populations**. Together they specify
model-agnostic algorithms. A simulation arises by binding such an algorithm to a concrete system
and executing the corresponding flow.

Companion packages can encapsulate entire model families (e.g., `MCXSpins` for Ising and Blume-Capel models), providing system definitions, update rules, and observables out of the box.

## Example

Sample a one-dimensional Gaussian target distribution via Metropolis.
The user defines the state, the proposal, and the log-weight; MonteCarloX decides whether to accept.

```julia
using Random, MonteCarloX

# Problem-specific: proposal and target distribution
propose(rng, x) = x + 0.5 * randn(rng)
logtarget(x) = -0.5 * x^2

function run(n = 100_000)
    rng = Xoshiro(42)
    mcmc = MetropolisSampler(rng, logtarget)   # configured Metropolis algorithm
    x, chain = 0.0, Float64[]
    for _ in 1:n
        x_new = propose(rng, x)
        if accept!(mcmc, x => x_new)           # algorithm decides
            x = x_new
        end
        push!(chain, x)                        # record, accepted or not
    end
    return chain, acceptance_rate(mcmc)
end
```

Replace `x` with a spin configuration, a parameter vector, or any other state. The algorithm
stays model-agnostic; the system-specific proposal and state-change operations change. The simulation
flow also follows the algorithm family: accept algorithms propose and decide, select algorithms
choose candidates, kinetic algorithms select events and waiting times, and population
algorithms coordinate member simulations.

## Algorithms

A target specifies what is sampled, a sampler makes a draw or decision, and a population
optionally coordinates several targets and samplers. These concepts specify algorithms without
encoding the user's system.

- **Targets**: fixed log-weights (`BoltzmannEnsemble`, any callable) or adaptive ones
  (`MulticanonicalEnsemble`, `WangLandauEnsemble`, `SAMCEnsemble`) that learn a flat histogram
  over an order parameter.
- **Samplers**: `MetropolisSampler`, `GlauberSampler` (accept/reject on a log-weight ratio),
  `GibbsSampler`, `HeatBathSampler` (draw from a conditional), `Gillespie` (continuous time
  from event rates), `ImportanceSampling` / `RejectionSampling` (independent draws).
- **Population coordination**: `Population` plus `exchange!` for parallel tempering and related
  coordinated algorithms — no separate type is required for every named method.
- The named methods these compose into are listed in the
  [algorithm catalogue](https://zierenberg.github.io/MonteCarloX.jl/dev/algorithms/catalogue/).

## Application domains

The [documentation](https://zierenberg.github.io/MonteCarloX.jl/dev) includes worked examples across several domains.
Each serves as a template whose algorithmic structure is independent of the specific system.

- **Bayesian inference**: posterior sampling for coin flips, linear regression, hierarchical models.
- **Statistical mechanics**: Ising and Blume-Capel models with importance sampling, multicanonical sampling, and parallel tempering.
- **Stochastic processes**: Poisson processes, birth-death dynamics, reversible dimerization via the Gillespie algorithm.
- **Large deviation theory**: multicanonical sampling of rare fluctuations in sums of random variables and the Ornstein-Uhlenbeck process.

## Installation

```julia
import Pkg; Pkg.add("MonteCarloX")
```

Optional companion package (from repository root):

```julia
using Pkg; Pkg.develop(path="MCXSpins")
```

## Documentation

Build locally:

```bash
julia --project=docs -e 'using Pkg; Pkg.instantiate(); include("docs/make.jl")'
```

## Testing

- Core: `julia --project -e 'using Pkg; Pkg.test()'`
- MCXSpins: `julia --project=MCXSpins -e 'using Pkg; Pkg.test()'`
