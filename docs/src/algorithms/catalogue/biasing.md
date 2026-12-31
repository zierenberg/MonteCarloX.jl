# Biasing and annealing

These examples reuse the [shared potential](target.md),
``U(x)=x^2/2+(x^2-1)^2/2``.

```@example biasing
using Random, Distributions, MonteCarloX, StatsBase, Plots

U(x) = x^2 / 2 + (x^2 - 1)^2 / 2
logtarget(x) = -U(x)
grid = range(-2, 2; length = 401)
reference = exp.(logtarget.(grid))
reference ./= sum(reference) * step(grid)
```

## Umbrella sampling

Add a harmonic bias to favor a region, then remove it through reweighting.
This single window illustrates the principle; multiple windows require overlap
and a method such as WHAM to combine them.
See [umbrella sampling](https://en.wikipedia.org/wiki/Umbrella_sampling) on Wikipedia.

```@example biasing
rng = Xoshiro(42)
logbias(x) = -(x - 1)^2
source(x) = logtarget(x) + logbias(x)
sampler = MetropolisSampler(rng, source)
x = 0.0
samples = Float64[]
for i in 1:50_000
    global x
    proposed = x + 0.4 * randn(rng)
    accept!(sampler, x => proposed) && (x = proposed)
    i > 1_000 && push!(samples, x)
end
iw = reweight(samples, source => logtarget)
edges = -2.0:0.1:2.0
centers = collect(edges[1:end-1] .+ step(edges) / 2)
h = StatsBase.normalize(fit(Histogram, samples, weights(iw), edges); mode = :pdf)
plot(centers, h.weights; label = "reweighted", xlabel = "x", ylabel = "density")
plot!(grid, reference; label = "target", linewidth = 2)
```

The plotted histogram is normalized over `[-2, 2]`; rare target regions need
sufficient overlap with the biased samples.

## Simulated annealing

Increase the inverse temperature while exploring the potential. This is an
optimization heuristic, not a way to collect equilibrium samples at one temperature.
See [simulated annealing](https://en.wikipedia.org/wiki/Simulated_annealing) on Wikipedia.

```@example biasing
rng_sa = Xoshiro(43)
x_sa = 0.0
history = Float64[]
for β in range(1, 50; length = 100)
    global x_sa
    sampler_sa = MetropolisSampler(rng_sa, x -> -β * U(x))
    for _ in 1:200
        proposed = x_sa + 0.4 * randn(rng_sa)
        accept!(sampler_sa, x_sa => proposed) && (x_sa = proposed)
    end
    push!(history, x_sa)
end
plot(history; label = "x", xlabel = "annealing stage", ylabel = "x")
```

Finite annealing does not guarantee a global optimum.
