# Gibbs and heat bath

These examples sample a discretized version of the [shared target](target.md):
``p(x) \propto e^{-U(x)}``, where ``U(x)=x^2/2+(x^2-1)^2/2``.

## Gibbs

Introduce an auxiliary variable ``z \mid x \sim \mathcal{N}(x,1)``. Alternately
draw `x` conditional on `z` and `z` conditional on `x`. Marginalizing `z`
recovers the discretized target for `x`.
See [Gibbs sampling](https://en.wikipedia.org/wiki/Gibbs_sampling) on Wikipedia.

```@example gibbs
using Random, Distributions, MonteCarloX, StatsBase, Plots

U(x) = x^2 / 2 + (x^2 - 1)^2 / 2
xs = collect(-2.0:0.1:2.0)
function conditional(state, i)
    if i == 1
        return (states = xs, logweights = [-U(x) - (state[2] - x)^2 / 2 for x in xs])
    end
    return Normal(state[1], 1)
end
rng = Xoshiro(42)
sampler = GibbsSampler(rng, conditional)
state = [0.0, 0.0]
samples = Float64[]
for i in 1:20_000
    state[1] = select!(sampler, state, 1)
    state[2] = select!(sampler, state, 2)
    i > 1_000 && push!(samples, state[1])
end
reference = exp.(-U.(xs))
reference ./= sum(reference)
histogram(samples; bins = -2.05:0.1:2.05, normalize = :probability,
          label = "Gibbs", xlabel = "x", ylabel = "probability")
plot!(xs, reference; label = "target", linewidth = 2)
```

## Heat bath

For a discrete system, `HeatBathConditional` constructs a Gibbs conditional from
the current state and the observable changes. Here the one site is `x`.
See [heat bath algorithm](https://en.wikipedia.org/wiki/Heat_bath_algorithm) on Wikipedia.

```@example gibbs
mutable struct Position <: AbstractSystem
    x::Float64
end
MonteCarloX.local_state(s::Position, i) = s.x
MonteCarloX.local_alternatives(s::Position, i) = filter(!=(s.x), xs)
MonteCarloX.delta_observable(s::Position, ::Val{:E}, i, x) = U(x) - U(s.x)
MonteCarloX.modify!(s::Position, i, x) = (s.x = x; nothing)

sys = Position(0.0)
heatbath = GibbsSampler(Xoshiro(43), HeatBathConditional(BoltzmannEnsemble(β = 1)))
samples_hb = Float64[]
for _ in 1:20_000
    modify!(sys, 1, select!(heatbath, sys, 1))
    push!(samples_hb, sys.x)
end
histogram(samples_hb; bins = -2.05:0.1:2.05, normalize = :probability,
          label = "heat bath", xlabel = "x", ylabel = "probability")
plot!(xs, reference; label = "target", linewidth = 2)
```
