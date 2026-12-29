# Algorithms

MonteCarloX builds **model-agnostic algorithms** from three concepts: **targets**, **samplers**,
and optional **populations**.

This distinction is the central organization of the package:

![Framework composition](../assets/framework_composition.svg)

MonteCarloX supplies the components that specify the algorithm and templates for the resulting
simulation flow. The system supplies model state, proposals, observable evaluation, and event
application. MonteCarloX does not prescribe a universal proposal, apply, or commit operation.

## Components

An algorithm combines:

1. a **target** — the law to be sampled;
2. a **sampler** — the draw or decision procedure;
3. optional **population coordination** among several targets and samplers.

The common constructors are:

```@example algos
using Random, MonteCarloX # hide
algorithm = MetropolisSampler(
    Xoshiro(42),
    BoltzmannEnsemble(β = 0.44),
)
```

This specifies canonical Metropolis sampling: a Metropolis accept sampler acting on a Boltzmann
target. The same construction principle gives:

| Algorithm | Composition |
|---|---|
| canonical Metropolis | Boltzmann target + Metropolis accept sampler |
| Bayesian Metropolis–Hastings | log-posterior target + accept sampler + proposal correction |
| importance sampling | proposal/target log-ratio + independent sampler |
| multicanonical | adaptive log-weight target + accept sampler |
| Wang–Landau | adaptive log-weight target + accept sampler |
| Gibbs | conditional target + select sampler |
| n-fold way | balance-derived rate target + kinetic sampler |

Some target state is adaptive. Whether an algorithm updates its target during
each visit or at a batch boundary is part of that algorithm's behavior, not a property of the
system.

### Targets

Targets specify the statistical or kinetic law. See [Targets](targets.md) for log-weights,
conditionals, source–target pairs, and event rates.

### Samplers

Samplers make the stochastic draw or decision: independent, accept, select, or kinetic.
See [Samplers](samplers.md) for the interfaces, loop shapes, and links to detailed method pages.

### Populations

Populations coordinate several target–sampler pairs through exchange, reduction, broadcasting,
gathering, or resampling. See [Populations](populations.md).

## Simulation

A **simulation** binds a model-agnostic algorithm to a particular system and executes it.
The model provides the operations that cannot be generic:

- initialize and store the state;
- propose valid moves or expose local alternatives;
- report observables, energy changes, conditionals, or rates;
- apply an accepted move or selected event;
- copy and transfer model state when a population algorithm requires it.

These operations are owned by the model package and are not a required MonteCarloX interface.

The same algorithm can run on a spin system, a particle configuration, a Bayesian parameter
vector, or another model. Replacing the system therefore reuses the algorithm; it does not
rewrite the sampling decision.

MonteCarloX provides templates for the algorithm-specific flows rather than one universal
simulation driver. The [Algorithm Catalogue](catalogue.md) records named compositions and
examples.

## Separation of concerns

| Responsibility | Belongs to |
|---|---|
| draw and make a stochastic decision | sampler |
| specify the desired or process-defining law | target |
| hold the configured target and decision state | algorithm instance |
| exchange, reduce, or resample several algorithms | population coordination |
| store model state and caches | system |
| propose, enumerate, and apply model changes | model / move |
| execute the algorithm-specific flow | simulation template |
| record, diagnose, and reweight results | measurement / analysis |

This boundary is the package's key invariant: model assumptions stay out of MonteCarloX's
algorithms, and algorithmic decisions do not have to be reimplemented by each system.

## Choosing an algorithm

| Goal | Algorithm interface | Entry point |
|---|---|---|
| Draw from a tractable distribution | direct sampling | `rand` |
| Correct independent proposal draws | importance sampling | [`ImportanceSampling`](@ref) |
| Obtain independent target draws from a bounded proposal | rejection sampling | [`RejectionSampling`](@ref) |
| Evolve a chain through proposed moves | accept algorithm | [`MetropolisSampler`](@ref), [`GlauberSampler`](@ref) |
| Draw from conditionals or candidate weights | select algorithm | [`GibbsSampler`](@ref), [`heat_bath_logweights`](@ref) |
| Evolve a rate-driven process in continuous time | kinetic algorithm | [`KineticSampler`](@ref) |
| Coordinate several configured algorithms | population algorithm | [`Population`](@ref) |

## See also

[Targets](targets.md) ·
[Samplers](samplers.md) ·
[Populations](populations.md) ·
[Algorithm Catalogue](catalogue.md)

## API reference

```@docs
AbstractSampler
```
