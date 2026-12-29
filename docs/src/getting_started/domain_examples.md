# Domain routes

The same target–sampler composition supports different model families. The examples below show
where a domain-specific model meets MonteCarloX; they do not define mandatory model interfaces.

## Statistical physics

For a spin model, the target is often canonical:

```@example domains
using Random, MonteCarloX # hide
rng = Xoshiro(42) # hide
target = BoltzmannEnsemble(β = 0.44)
sampler = MetropolisSampler(rng, target)
```

The model package owns the spin state and update:

```julia
for _ in 1:nsteps
    delta = model_specific_spin_change(system, rng)
    accept!(sampler, delta) && model_specific_apply!(system, delta)
end
```

Names prefixed `model_specific_` are placeholders: the model supplies them, and MonteCarloX
prescribes neither their names nor their signatures.

Replace the target with a multicanonical or Wang–Landau log-weight for flat-histogram work.
Coordinate a temperature schedule with `Population` and `exchange!`.

## Bayesian inference

A log-posterior is a log-weight:

```@example domains
logprior(θ) = -sum(abs2, θ) / 2 # hide
loglikelihood(data, θ) = -sum(abs2, data .- θ[1]) / 2 # hide
data = randn(rng, 10) # hide
logposterior(θ) = logprior(θ) + loglikelihood(data, θ)
sampler = MetropolisSampler(rng, logposterior)
```

A parameter model provides proposals and applies accepted parameter vectors:

```julia
for _ in 1:nsteps
    proposed = model_specific_parameter_proposal(rng, θ)
    accept!(sampler, θ => proposed; correction = model_specific_logq_ratio(θ, proposed)) &&
        (θ = proposed)
    push!(posterior_samples, copy(θ))
end
```

Use explicit endpoints for nonlinear posterior targets. If the conditional distributions are
known, `GibbsSampler` avoids a proposal step.

## Computational neuroscience

This route currently uses the general select and kinetic machinery. For example, a spiking
process may expose event rates:

```julia
sampler = KineticSampler(rng)
new_time, event = step!(sampler, model_specific_rates(network))
isnothing(event) || model_specific_apply_spike!(network, event, new_time)
```

MonteCarloX supplies event selection and waiting time. The model supplies network state,
connectivity, source rates, spike/application semantics, and measurements. There is not yet a
separate MonteCarloX neuroscience subsystem.

## Common diagnostics

- Importance sampling: inspect `ess(iw)` and weight concentration.
- MCMC: inspect acceptance rate, autocorrelation, effective sample size, and convergence
  diagnostics across chains.
- Kinetic sampling: distinguish event-count averages from time-weighted averages.
- Populations: track exchange rates and collect samples by schedule index after exchange.
