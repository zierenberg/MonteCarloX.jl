# N-fold way

The n-fold way selects a local transition according to balance-induced rates and
advances the clock, rather than proposing and rejecting individual moves. Here
`x` takes one of three values in the [shared potential](target.md).
See [kinetic Monte Carlo](https://en.wikipedia.org/wiki/Kinetic_Monte_Carlo) on Wikipedia.

```@example nfold
using Random, MonteCarloX, Plots

U(x) = x^2 / 2 + (x^2 - 1)^2 / 2
mutable struct Position <: AbstractSystem
    x::Float64
end
MonteCarloX.nsites(::Position) = 1
MonteCarloX.local_alternatives(s::Position, i) = filter(!=(s.x), [-1.5, 0.0, 1.5])
MonteCarloX.partners(::Position, i) = ()
MonteCarloX.delta_observable(s::Position, ::Val{:E}, i, x) = U(x) - U(s.x)
MonteCarloX.modify!(s::Position, i, x) = (s.x = x; nothing)

sys = Position(0.0)
source = SiteEvents(sys, NFoldRates(BoltzmannEnsemble(β=1.0)))
kmc = Gillespie(Xoshiro(42))
times, states = [0.0], [sys.x]
for _ in 1:100
    t, event = step!(kmc, source)
    isnothing(event) && break
    modify!(source, event, t)
    push!(times, t)
    push!(states, sys.x)
end
plot(times, states; seriestype = :steppost, label = "x", xlabel = "time", ylabel = "x")
```

Event times are irregular: equilibrium time averages weight each state by its waiting
time. `SiteEvents` and `NFoldRates` are experimental; see [event handlers](../event_handlers.md).
