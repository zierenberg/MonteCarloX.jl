# Continuous-time template

Gillespie samples an event from its rates and advances the simulation clock by a random
waiting time. The model defines its event source and how each event modifies the state.

```julia
using Random, StatsBase, MonteCarloX

mutable struct Decay
    n::Int
end

MonteCarloX.event_source(sys::Decay) = [float(max(sys.n, 0))]
MonteCarloX.modify!(sys::Decay, event, t) = (sys.n = max(sys.n - 1, 0))
MonteCarloX.observe!(sys::Decay, event, t) = nothing

function main()
    sys = Decay(50)
    alg = Gillespie(Xoshiro(1))
    obs = Measurements((n = (s -> float(s.n)),), collect(0.0:0.5:10.0))

    advance!(alg, sys, 10.0; observe! = (s, event, t) -> measure!(obs, s, t))
    return time(alg), sys.n, length(data(obs, :n))
end

main()
```

Use `step!(alg, event_source(sys))` instead of `advance!` when the caller needs to control each
event explicitly.
