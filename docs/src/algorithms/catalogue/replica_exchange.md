# Replica exchange

Each member samples a different version of the [same target](target.md). The first
samples the prior, the last the posterior, and intermediate members interpolate by
raising the likelihood to ``r``. Exchanges let a configuration travel through
the less constrained distributions and return to the posterior.
See [parallel tempering](https://en.wikipedia.org/wiki/Parallel_tempering) on Wikipedia.

Equivalently, each member samples a different potential at the same temperature:
lower ``r`` lowers the barrier. This is **likelihood/Hamiltonian tempering**,
not a schedule of physical temperatures. Parallel tempering is replica exchange using
different temperatures; see the [shared problem](target.md).

```@example tempering
using Random, Distributions, MonteCarloX, Plots

prior = Normal(0, 1)
loglikelihood(x) = -(x^2 - 1)^2 / 2
logtarget(x, r) = logpdf(prior, x) + r * loglikelihood(x)

mutable struct Position
    x::Float64
end

function tempering_chain(n = 30_000)
    rs = [0.0, 0.1, 0.25, 0.5, 1.0]
    pop = Population(init(:threads), length(rs)) do i
        rng = Xoshiro(42 + i)
        (MetropolisSampler(rng, x -> logtarget(x, rs[i])), Position(-2.0))
    end
    samples = Float64[]
    for iteration in 1:div(n, 20)
        with_parallel(pop) do _, state, sampler
            for _ in 1:20
                proposed = state.x + 0.4 * randn(sampler.rng)
                accept!(sampler, state.x => proposed) && (state.x = proposed)
            end
        end
        if iteration > 50
            member = findfirst(==(length(rs)), indices(pop))
            push!(samples, systems(pop)[member].x)
        end
        exchange!(pop, state -> state.x)
    end
    return samples
end
samples = tempering_chain()
```

`exchange!` swaps log-weights, not positions. `indices(pop)` therefore identifies which
member currently carries the posterior; collecting a fixed member would mix targets.

```@example tempering
grid = range(-4, 4; length = 801)
reference = exp.(logtarget.(grid, 1))
reference ./= sum(reference) * step(grid)
p1 = histogram(samples; normalize = :pdf, bins = 80, label = "posterior rung",
               xlabel = "x", ylabel = "density")
plot!(p1, grid, reference; label = "target", linewidth = 2)
p2 = plot(samples; label = "x", xlabel = "exchange interval", ylabel = "x")
plot(p1, p2; layout = (2, 1), size = (700, 600))
```

This shallow barrier does not require replica exchange; the example illustrates
the machinery. Any improvement depends on the target, proposal, and schedule.

## [Parallel tempering](@id catalogue-parallel-tempering)

For a temperature schedule, keep the potential fixed and vary its inverse temperature.
Here the last rung, ``\beta=1``, is the original target.
See [parallel tempering](https://en.wikipedia.org/wiki/Parallel_tempering) on Wikipedia.

```@example tempering
U(x) = x^2 / 2 + (x^2 - 1)^2 / 2
βs = [0.2, 0.4, 0.7, 1.0]
pt = Population(init(:threads), length(βs)) do i
    (MetropolisSampler(Xoshiro(100 + i), x -> -βs[i] * U(x)), Position(0.0))
end
trace = Float64[]
for iteration in 1:1_500
    with_parallel(pt) do _, state, sampler
        for _ in 1:20
            proposed = state.x + 0.4 * randn(sampler.rng)
            accept!(sampler, state.x => proposed) && (state.x = proposed)
        end
    end
    if iteration > 50
        member = findfirst(==(length(βs)), indices(pt))
        push!(trace, systems(pt)[member].x)
    end
    exchange!(pt, state -> state.x)
end
histogram(trace; normalize = :pdf, bins = 80, label = "β = 1",
          xlabel = "x", ylabel = "density")
plot!(grid, reference; label = "target", linewidth = 2)
```
