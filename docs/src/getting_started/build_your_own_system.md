# Bring your own model

MonteCarloX owns targets and samplers. Your model owns state, proposals, selection candidates,
rates, event application, observables, and copying.

## What to implement

1. A system state and initialization function.
2. One update interface:
   - proposal plus accepted-state application;
   - conditional or candidate selection plus state application;
   - rates plus event application.
3. The target information needed by the sampler.
4. Observation and export routines.
5. State-copy semantics if population coordination is used.

No MonteCarloX base type or move name is required.

## Acceptance-based update

```julia
mutable struct ModelState
    parameters::Vector{Float64}
end

function model_specific_step!(state, sampler, rng)
    proposed = propose_in_model(rng, state)
    change = observable_change(state, proposed)
    accept!(sampler, change) && apply_in_model!(state, proposed)
    return nothing
end
```

Names prefixed `model_specific_` are placeholders: the model supplies them, and MonteCarloX
prescribes neither their names nor their signatures.

Pass a bare change only when every target term on that observable is linear. Otherwise pass the
old and new observable values:

```@setup byo
using Random, MonteCarloX
sampler = MetropolisSampler(Xoshiro(1), BoltzmannEnsemble(β = 0.5))
old_observable, new_observable = 1.0, 0.7
```

```@example byo
accept!(sampler, old_observable => new_observable)
```

For multiple observables, use a named tuple. The model may instead compute the complete log-ratio
and call `accept_logratio!`.

## Selection-based update

For Gibbs sampling:

```julia
conditional(state, i) = model_conditional(state, i)
sampler = GibbsSampler(rng, conditional)
state[i] = select!(sampler, state, i)
```

For a finite candidate set, return `(states = ..., logweight = ...)`. Each state must be
represented consistently, and at least one log-weight must be finite.

## Kinetic update

```julia
sampler = KineticSampler(rng)
rates = model_specific_rates(state)
new_time, event = step!(sampler, rates)
isnothing(event) || model_specific_apply_event!(state, event, new_time)
```

To let the sampler ask for the rates instead, give it the map from your state to them. Nothing
is required of the state itself — the closure is the whole interface, as a `GibbsSampler`'s
conditional is:

```julia
sampler = KineticSampler(rng, model_specific_rates)
new_time, event = step!(sampler, state)
```

For a maintained rate structure, have that closure return it: an `EventRateTree` for `O(log N)`
updates when an event touches few rates, or an `EventQueue` the model pushes future events into.
A rate that varies continuously in time takes `step!(sampler, λ, λ_max)`, which thins.

`advance!` is an optional loop template. It requires an event-application callback; `step!`
remains the fully explicit primitive.

## Population-ready state

For population algorithms, the model must define what a copy means. A deep copy is often required:
caches, RNG state, and mutable buffers must not remain shared unintentionally.

Exchange changes which target a member holds; it does not automatically move the model state.
Population annealing additionally requires safe resampling and transfer of selected states.
Until a backend-independent resampling collective exists, implement this in the model/application
layer.

## Agent implementation checklist

For a coding agent or contributor integrating a new model:

1. Identify whether the workflow is independent, accept, select, kinetic, or population.
2. Define the target independently of state-mutation code.
3. Preserve the model package's own function names.
4. Call the smallest relevant sampler primitive.
5. Apply state changes only in model-owned code.
6. Add a smoke test that checks one decision and one state transition.
7. Add a statistical test only where a stable reference exists.
8. Do not introduce a model base type or mandatory protocol into MonteCarloX.

See the [Algorithms overview](../algorithms/index.md#Simulation) for the conceptual boundary and
the [Catalogue](../algorithms/catalogue.md) for complete recipes.

## Optional adapter hooks

MonteCarloX declares none. A site vocabulary — `local_alternatives`, `partners`,
`delta_observable`, `modify!` and `length` — lives in MCXSpins, alongside the components that
reach for it: `HeatBathConditional`, `SiteEvents` and `NFoldRates`. A model that drives the
sampler primitives directly needs none of it.
