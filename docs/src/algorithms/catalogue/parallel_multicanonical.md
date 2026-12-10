# Parallel multicanonical sampling

Several walkers share a bias for the [same target](target.md). Each collects a
histogram, then the population merges counts, updates the bias, and distributes it.
See [multicanonical ensemble](https://en.wikipedia.org/wiki/Multicanonical_ensemble) on Wikipedia.

```@example parallelmuca
using Random, Distributions, MonteCarloX, StatsBase, Plots

prior = Normal(0, 1)
logtarget(x) = logpdf(prior, x) - (x^2 - 1)^2 / 2
edges = -3.0:0.1:3.0
mutable struct Position
    x::Float64
end
pop = Population(init(:threads), 4) do i
    (MetropolisSampler(Xoshiro(42 + i), MulticanonicalEnsemble(edges)), Position(0.0))
end

for _ in 1:10
    with_parallel(pop) do _, state, sampler
        reset!(logweight(sampler))
        for _ in 1:10_000
            proposed = state.x + 0.4 * randn(sampler.rng)
            correction = logtarget(proposed) - logtarget(state.x)
            accept!(sampler, state.x => proposed; correction) && (state.x = proposed)
        end
    end
    merge_statistics!(pop)
    on_root(pop) do _, _, sampler
        update_logweight!(logweight(sampler); mode = :simple)
    end
    distribute_logweight!(pop)
end
centers = get_centers(logweight(first(samplers(pop))))
plot(centers, get_values(logweight(first(samplers(pop))));
     xlabel = "x", ylabel = "log bias", label = "learned bias")
```

The correction adds the fixed target; the adaptive ensemble owns the bias.
The fixed-length rounds illustrate the collective workflow, not convergence.
Freeze the resulting table and reweight production samples as in
[multicanonical sampling](multicanonical.md).
