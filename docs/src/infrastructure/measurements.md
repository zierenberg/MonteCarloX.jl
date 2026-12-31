# Measurements

A measurement is an **observable** paired with a **container**, and a set of them shares one
**schedule**. That separation is the whole idea: *what* to record is a function of your
system, *where* it goes is a container you choose, and *when* it happens is a clock you
supply.

All of it is optional. `Measurements` is a convenience over `push!`-ing into your own
vectors, and every example in this manual would work with plain arrays. It earns its place
when several observables share a schedule, when the schedule is a list of times rather than
an interval, or when a replica has to record which schedule rung it sat on.

## Building a set

Fields are given as a `NamedTuple`. A bare observable records to `Float64[]`; write
`observable => container` for anything else.

```@example meas
using Random, StatsBase, MonteCarloX, MCXSpins

sys  = IsingSystem([8, 8]); init!(sys, :random, rng = Xoshiro(1))
mcmc = MetropolisSampler(Xoshiro(1), BoltzmannEnsemble(β = 0.44))
sweep!(sys, mcmc, n) = (for _ in 1:n, _ in 1:length(sys.spins); spin_flip!(sys, mcmc); end)

obs = Measurements((E  = energy,                                   # → Float64[]
                    M  = magnetization,                            # → Float64[]
                    hE = energy => BinnedObject(-128:4:128, 0)),   # → a histogram
                   interval = 10)

for sweep in 1:1_000
    sweep!(sys, mcmc, 1)
    measure!(obs, sys, sweep)
end

(; samples = length(data(obs, :E)), counts = sum(values(data(obs, :hE))))
```

A one-field set needs the usual trailing comma: `Measurements((E = energy,))`.

The observable is called as `observable(sys)`, so anything callable works — a named function
from a model package, or a closure over whatever `sys` happens to be:

```@example meas
using MonteCarloX # hide
Measurements((N = (s -> s.N) => Int[],
              x = (s -> s.position[1]),))
```

Containers only need `push!` and `empty!`. That covers `Vector`, `StatsBase.Histogram`,
and [`BinnedObject`](binned.md) — the last two accumulate a distribution instead of a trace,
which is what a [flat-histogram](../algorithms/targets.md#Adaptive-log-weights) or
[WHAM](reweighting.md#Multiple-histograms-and-WHAM) analysis consumes.

## Schedules

The schedule is fixed by how you construct the set, and it decides the `measure!` signature.

| Construction | Schedule | Call | Typical loop |
|---|---|---|---|
| `Measurements(obs)` | [`AlwaysSchedule`](@ref) | `measure!(obs, sys)` | you already control the cadence |
| `Measurements(obs; interval = n)` | [`IntervalSchedule`](@ref) | `measure!(obs, sys, t)` | sweep-counted MCMC |
| `Measurements(obs, times)` | [`TimedSchedule`](@ref) | `measure!(obs, sys, t)` | continuous-time / Gillespie |

**No schedule** is the default and the simplest thing: every call records, and no clock is
passed. Pass a time to such a set and it raises rather than silently ignoring it.

**An interval** records when the supplied clock passes the next multiple. The clock is
whatever you count in — sweeps, steps, or a physical time — and the first call records, so
`interval = 10` over 1000 sweeps yields 101 samples, as above.

**A list of times** is for processes that advance in uneven jumps. Each `measure!` consumes
*every* checkpoint the event has crossed, so a single long waiting time still fills the
intervening entries and the trace stays on the requested grid. [`is_complete`](@ref) reports
when the last checkpoint has passed, which is the natural stopping criterion:

```@setup kmc
using Random, MonteCarloX
mutable struct Counter
    N :: Int
end
modify!(sys::Counter, event, t) = (sys.N += 1)      # one birth per event
sys = Counter(0)
kmc = KineticSampler(Xoshiro(1), _ -> 2.0)          # a constant rate: a Poisson process
T   = 10.0
```

```@example kmc
measurements = Measurements((population = (s -> s.N),), collect(0.0:0.5:T))
measure!(measurements, sys, time(kmc))          # record the initial state

advance!(kmc, sys, T;
    modify!  = modify!,
    observe! = (sys, event, t) -> measure!(measurements, sys, t),
)
```

## Reading the data

```@example meas
obs = Measurements((E = (s -> s.E),), collect(0.0:0.5:1.0)) # hide
measure!(obs, (E = 1.0,), 0.0) # hide
data(obs, :E)        # the container itself
obs[:E]              # the Measurement (observable and container)
obs[:E].data         # equivalent to data(obs, :E)
times(obs)           # the requested grid, for a TimedSchedule
is_complete(obs)     # has the last checkpoint passed? (always false for the open-ended ones)
reset!(obs)          # clear every container and the schedule state, keep the binning
labels(obs)          # recorded source labels, if any
nothing # hide
```

The set of fields is fixed at construction — a `NamedTuple`, not a dictionary — so field
access resolves statically and `measure!` stays allocation-free in the loop. There is
deliberately no `setindex!`.

`reset!` is the idiom between phases: thermalize, `reset!`, then produce. For a
histogram-backed field it zeros the counts while preserving the bins, so the binning you
chose survives the reset.

## Labels: which source a sample came from

In a [replica-exchange](../algorithms/catalogue/replica_exchange.md) run, a member's
parameter changes under it as the schedule permutes, so a bare trace mixes rungs. Pass
`label` and each tick records where it came from:

```@setup labels
using Random, StatsBase, MonteCarloX
mutable struct Position
    x :: Float64
end
β = 2.0
U(x) = x^4 / 4 - β * x^2 / 2                 # two wells at ±√β, barrier β²/4
energy(p::Position) = U(p.x)
sweep!(sys, sampler, n) = for _ in 1:n
    x′ = sys.x + 0.4 * randn(sampler.rng)
    accept!(sampler, energy(sys) => U(x′)) && (sys.x = x′)
end
pop = Population(init(:threads), 4) do k
    (MetropolisSampler(Xoshiro(k), BoltzmannEnsemble(β = 0.5k)), Position(-sqrt(β)))
end
i   = 1
sys = first(systems(pop))
obs = Measurements((E = energy,); interval = 1)
for s in 1:4_000                              # a run already in progress
    sweep!(sys, samplers(pop)[i], 1)
    measure!(obs, sys, s; label = indices(pop)[i])
    s % 100 == 0 && exchange!(pop, energy)    # the rung under member i changes
end
sweep = 4_001
```

```@example labels
measure!(obs, sys, sweep; label = indices(pop)[i])     # which rung this member now holds
```

Afterwards [`sort_samples`](@ref) sorts the trace back into one series per rung. It reads the
`Measurements` itself, so the labels never travel apart from the values they belong to:

```@example labels
sorted = sort_samples(obs, :E, size(pop))               # one Measurements, or a vector of them
taus   = autocorrelation_time(sorted)                                # one τ per schedule index
```

`labeltype` at construction sets what a label may be — `Int` by default, which sorts into a
vector, one entry per source; any other identifier (a `Symbol`, say) sorts into a dictionary.
Labels are stored only on ticks where you passed one.

## Several members

A `Measurements` holds no notion of parallelism: give each member its own, and combine the
traces explicitly when you want a population-wide answer.

```@example labels
obs = [Measurements((E = energy,)) for _ in 1:size(pop)]

for _ in 1:1_000
    with_parallel(pop) do i, sys, sampler
        sweep!(sys, sampler, 1)
        measure!(obs[i], sys)
    end
end

traces = gather_to_root(pop, [data(o, :E) for o in obs])
```

## API reference

```@docs
Measurement
Measurements
MeasurementSchedule
AlwaysSchedule
IntervalSchedule
TimedSchedule
measure!
labels
times(m::Measurements{K, TimedSchedule}) where K
data(m::Measurements, key::Symbol)
is_complete
reset!(measurement::Measurement)
reset!
reset!(measurements::Measurements)
```
