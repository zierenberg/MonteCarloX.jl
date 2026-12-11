# Kinetic Monte Carlo

Kinetic Monte Carlo selects an event and advances a physical or model-defined clock.
If rates are constant between events, the waiting time is exponential with rate
`sum(rates)` and the event is selected in proportion to its rate.

## Fixed rates

Two independent event types occur at fixed rates. Here the system is simply a
pair of event counts:

```@example kmc
using Random, MonteCarloX

kmc = Gillespie(Xoshiro(42))
fixed_rates = [0.2, 0.1]
counts = zeros(Int, 2)
for _ in 1:100
    t, event = step!(kmc, fixed_rates)
    counts[event] += 1
end
(time = time(kmc), counts = counts)
```

## State-dependent rates

Now imagine a set of spins that can each flip **once**. Each unflipped spin has
rate `0.2`; the total rate decreases as the spins flip. This is an irreversible
toy model, not equilibrium Ising dynamics.

```@example kmc
mutable struct OneWaySpins
    unflipped::BitVector
end
rates(sys::OneWaySpins) = 0.2 .* sys.unflipped

sys = OneWaySpins(trues(50))
kmc = Gillespie(Xoshiro(43))
while any(sys.unflipped)
    t, event = step!(kmc, rates(sys))
    sys.unflipped[event] = false
end
time(kmc)
```

The rates change **at events**, but are constant between them. A rate that changes
continuously with time needs an inhomogeneous waiting-time method; passing a
function to `step!` evaluates it at the current time and does not provide that.

## Measurements at fixed times

Event times are irregular. To measure a piecewise-constant state on a regular
grid, record **before** applying the event, including all checkpoints crossed
by the waiting time:

```@example kmc
sys = OneWaySpins(trues(50))
kmc = Gillespie(Xoshiro(44))
measurements = Measurements((remaining = s -> count(s.unflipped),), collect(0.0:0.1:10.0))
while !is_complete(measurements)
    t, event = step!(kmc, rates(sys))
    measure!(measurements, sys, t)
    is_complete(measurements) && break
    isnothing(event) && break
    sys.unflipped[event] = false
end
data(measurements, :remaining)
```

The schedule also fills remaining checkpoints if no events remain. For time
averages, weight states by their waiting times rather than averaging event samples.

## [Ising: n-fold way](@id kmc-ising)

For rejection-free Ising dynamics, `MCXSpins` supplies the local transitions and
energy changes; `SiteEvents` maintains their rates:

```@example kmc
using MCXSpins

ising = IsingSystem([8, 8]; J = 1)
init!(ising, :random; rng = Xoshiro(45))
source = SiteEvents(ising, NFoldRates(BoltzmannEnsemble(β = 0.44)))
ising_alg = Gillespie(Xoshiro(46))
for _ in 1:1_000
    t, event = step!(ising_alg, source)
    isnothing(event) && break
    modify!(source, event, t)
end
time(ising_alg)
```

The rates come from a balance rule and change after each spin flip. See
[event handlers](event_handlers.md) and the [n-fold way](catalogue/n_fold_way.md).

## API reference

```@docs
AbstractKineticSampler
Gillespie
next
step!
next_time
next_event
advance!
reset!(kmc::AbstractKineticSampler)
```
