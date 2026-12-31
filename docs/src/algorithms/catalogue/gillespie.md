# Gillespie

Gillespie's stochastic simulation algorithm (SSA), the *direct method*: a
[`KineticSampler`](@ref) drawing from a rate source — an exponential waiting time from the total
rate, then an event proportional to the rates. The algorithm is the pairing, not a type of its
own; [`GillespieSampler`](@ref) is the constructor that fixes the rate source, so
`step!(sampler)` needs no argument.
See [Gillespie algorithm](https://en.wikipedia.org/wiki/Gillespie_algorithm) on Wikipedia.

The example samples a birth–death process: births at constant rate `2`, each individual dying at
rate `0.2`, with the rates changing after every event — which is why it passes the rates to
`step!` each time instead of storing them.

```@example gillespie
using Random, MonteCarloX, Plots

function birth_death(n_events = 1_000)
    rng = Xoshiro(42)
    kmc = KineticSampler(rng)
    n = 0
    times, counts = [0.0], [n]
    for _ in 1:n_events
        t, event = step!(kmc, [2.0, 0.2 * n])
        isnothing(event) && break
        n += event == 1 ? 1 : -1
        push!(times, t)
        push!(counts, n)
    end
    return times, counts
end
times, counts = birth_death()
plot(times, counts; seriestype = :steppost, label = "population",
     xlabel = "time", ylabel = "count")
```

The recorded times are event times, not equally spaced observations. For time
averages, weight states by their waiting times.
