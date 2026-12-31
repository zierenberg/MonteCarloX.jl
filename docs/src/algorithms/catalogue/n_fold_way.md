# N-fold way

The n-fold way (Bortz–Kalos–Lebowitz) selects a local transition according to balance-induced
rates and advances a clock, rather than proposing moves and rejecting most of them. It is a
Gillespie algorithm whose rates come from an equilibrium target: the kinetic sampler's clock over
[`transition_rate`](@ref), the continuous-time reading of the same
[`BalanceFunction`](@ref) that the Metropolis accept step applies. Time averages then equal the
ensemble averages of the embedded chain.
See [kinetic Monte Carlo](https://en.wikipedia.org/wiki/Kinetic_Monte_Carlo) on Wikipedia.

MonteCarloX contributes exactly two pieces: an [`EventRateTree`](@ref), which updates and samples
rates in `O(log N)`, and `transition_rate`. Everything else — which local states a site has, and
whose rates an event invalidates — is the model's, so the refresh loop is written where the
topology is known. Here `x` takes one of three values in the
[shared potential](target.md), and the whole "lattice" is one site.

```@example nfold
using Random, MonteCarloX, Plots

U(x) = x^2 / 2 + (x^2 - 1)^2 / 2
alternatives = [-1.5, 0.0, 1.5]

mutable struct Position
    x::Float64
end

## the rate rule: the balance function, read as a rate instead of a probability
lw = BoltzmannEnsemble(β = 1.0)
rate(sys, x_new) = transition_rate(MetropolisBalance(), logweight(lw, U(x_new) - U(sys.x)))

## the model maintains its own ledger -- one slot per candidate transition
function refresh!(rates, sys)
    for (a, x_new) in enumerate(alternatives)
        rates[a] = x_new == sys.x ? 0.0 : rate(sys, x_new)
    end
    return rates
end

sys = Position(0.0)
rates = refresh!(EventRateTree(length(alternatives)), sys)
kmc = KineticSampler(Xoshiro(42))

times, states = [0.0], [sys.x]
for _ in 1:100
    t, event = step!(kmc, rates)
    isnothing(event) && break
    sys.x = alternatives[event]        # apply
    refresh!(rates, sys)               # and re-rate what the move invalidated
    push!(times, t)
    push!(states, sys.x)
end
plot(times, states; seriestype = :steppost, label = "x", xlabel = "time", ylabel = "x")
```

On a lattice the only thing that changes is the bookkeeping: the tree holds `n_sites × n_states`
slots, and `refresh!` touches site `i` and its neighbours instead of everything. That loop is what
MCXSpins' `SiteEvents` packages for spin systems — it holds the system, which is why it lives
there rather than among MonteCarloX's event sources.

Event times are irregular: equilibrium time averages weight each state by its waiting
time, not by the number of events.
