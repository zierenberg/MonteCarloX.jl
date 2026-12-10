# Gillespie

Sample a simple birth–death process. Births occur at constant rate `2`; each
individual dies at rate `0.2`. The rates change after each event.
See [Gillespie algorithm](https://en.wikipedia.org/wiki/Gillespie_algorithm) on Wikipedia.

```@example gillespie
using Random, MonteCarloX, Plots

function birth_death(n_events = 1_000)
    rng = Xoshiro(42)
    kmc = Gillespie(rng)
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
