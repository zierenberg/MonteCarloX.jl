# Choose an algorithm

Choose from the information available from the model. You do not first choose a package-specific
model interface.

## Decision table

| Situation | Target | Sampler | Typical call |
|---|---|---|---|
| The target is directly sampleable | no MCX correction needed | `rand` | `rand(rng, target)` |
| Proposals are independent and cheap | proposal–target log-ratio | `ImportanceSampling` | `sample!(sampler, n)` |
| Independent target samples are required and a global bound exists | proposal–target envelope | `RejectionSampling` | `sample!(sampler, n)` |
| A model proposes one state transition | fixed or adaptive log-weight | accept sampler | `accept!(sampler, old => new)` |
| A valid conditional is available | conditional | `GibbsSampler` | `select!(sampler, state, i)` |
| Discrete local candidates are available | candidate log-weights, e.g. `heat_bath_logweights` | `GibbsSampler` | `select!(sampler, ...)` |
| The model defines event rates | rates | `KineticSampler` | `step!(sampler, rates)` |
| Several chains need exchange or pooled adaptation | member targets and samplers | `Population` | `with_parallel`, `exchange!`, or collectives |

## Independent sampling

Use importance sampling when retaining every proposal is acceptable and weighting is cheaper
than rejecting. Use rejection sampling only when a finite global bound is known. The bound
cannot be proved by checking sampled points.

## Markov-chain Monte Carlo

Use an accept sampler when the model naturally proposes transitions. Pass a bare difference only
for a linear log-weight; otherwise pass endpoints:

```@setup choose
using Random, MonteCarloX
sampler   = MetropolisSampler(Xoshiro(1), BoltzmannEnsemble(β = 0.5))
composite = MetropolisSampler(Xoshiro(2),
                BoltzmannEnsemble(:E; β = 0.5) + MulticanonicalEnsemble(:M, 0:1.0:4))
old, proposed, ΔE, M_old, M_new = 1.0, 0.7, -0.3, 1.5, 2.5
```

```@example choose
accept!(sampler, old => proposed)
accept!(composite, (E = ΔE, M = M_old => M_new))
nothing # hide
```

For asymmetric proposals, provide the reverse/forward proposal log-ratio through `correction`.
If the complete ratio is already computed, use `accept_logratio!`.

Use a select sampler when the model provides a valid conditional or a complete candidate set.
Selection does not mean "accept a proposal"; it means draw the next state directly from the
conditional. A sampled value may equal the current state.

## Kinetic Monte Carlo

Use kinetic sampling when a model defines rates rather than a transition proposal. The sampler
selects an event proportional to its rate and draws the waiting time. Rates that vary in time,
rather than with the state, take `step!(sampler, λ, λ_max)` so that they are thinned rather than
frozen:

```julia
new_time, event = step!(sampler, rates)
model_specific_apply!(system, event, new_time)
```

Names prefixed `model_specific_` are placeholders: the model supplies them, and MonteCarloX
prescribes neither their names nor their signatures.

This is selection plus time. For time-dependent rates, use an appropriate inhomogeneous-time
method rather than assuming a function passed to `step!` performs thinning.

## Population coordination

Add a population only after a single member works:

- parallel tempering or replica exchange: `exchange!`;
- parallel multicanonical: `merge_statistics!` and `distribute_logweight!`;
- population-wide checks: `with_parallel(...; combine=...)`;
- joined adaptive-window estimates: `gather_to_root` the members' histograms and sources, then `wham`.

Start with one member and one correct update loop. A population coordinates correct member
algorithms; it does not repair a wrong local move.

## Next pages

- [Targets](../algorithms/targets.md) for log-weights, conditionals, and rates.
- [Samplers](../algorithms/samplers.md) for independent, MCMC, and kinetic interfaces.
- [Populations](../algorithms/populations.md) for coordination and collectives.
- [Domain routes](domain_examples.md) for statistical physics, Bayesian inference, and a brief
  computational-neuroscience route.
- [Catalogue](../algorithms/catalogue.md) for named algorithm recipes.
