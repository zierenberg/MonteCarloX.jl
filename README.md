<img src="logo/banner.png" alt="MonteCarloX.jl" width="800" />

[![Docs: dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://zierenberg.github.io/MonteCarloX.jl/dev)
[![CI: core](https://github.com/zierenberg/MonteCarloX.jl/actions/workflows/CI_core.yml/badge.svg)](https://github.com/zierenberg/MonteCarloX.jl/actions/workflows/CI_core.yml)
[![CI: examples](https://github.com/zierenberg/MonteCarloX.jl/actions/workflows/CI_examples.yml/badge.svg)](https://github.com/zierenberg/MonteCarloX.jl/actions/workflows/CI_examples.yml)
[![codecov](https://codecov.io/gh/zierenberg/MonteCarloX.jl/branch/main/graph/badge.svg?token=FUn6qFnsSN)](https://codecov.io/gh/zierenberg/MonteCarloX.jl)

MonteCarloX.jl is a modular Monte Carlo framework in Julia.
It separates the sampler from the system under study:
the user defines the system state and proposes changes; MonteCarloX provides the acceptance criterion.
Because the sampler is independent of the model, every simulation becomes a template — replacing the system yields a new application without modifying the loop.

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
    mcmc = MetropolisSampler(rng, logtarget)   # sampler: reusable for any log-weight
    x, chain = 0.0, Float64[]
    for _ in 1:n
        x_new = propose(rng, x)
        if accept!(mcmc, x => x_new)           # MonteCarloX decides
            x = x_new
        end
        push!(chain, x)                        # record, accepted or not
    end
    return chain, acceptance_rate(mcmc)
end
```

Replace `x` with a spin configuration, a parameter vector, or any other state —
the sampler and the loop remain the same.
Swap the target for a `MulticanonicalEnsemble` or `WangLandauEnsemble` and the same sampler
becomes a flat-histogram method: the sampler decides, the log-weight says what to sample.

## Samplers and algorithms

A **sampler** makes the decision; an **algorithm** is a sampler combined with a target,
sometimes a population, and your moves. Only the samplers are types.

- **Samplers**: `MetropolisSampler`, `GlauberSampler` (accept/reject on a log-weight ratio),
  `GibbsSampler`, `HeatBathSampler` (draw from a conditional), `Gillespie` (continuous time
  from event rates), `ImportanceSampling` / `RejectionSampling` (independent draws).
- **Targets**: fixed log-weights (`BoltzmannEnsemble`, any callable) or adaptive ones
  (`MulticanonicalEnsemble`, `WangLandauEnsemble`, `SAMCEnsemble`) that learn a flat histogram
  over an order parameter.
- **Populations**: `Population` plus `exchange!` for parallel tempering, replica-exchange
  Wang–Landau and parallel multicanonical — no separate type per method.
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
