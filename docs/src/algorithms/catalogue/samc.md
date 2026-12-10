# Stochastic approximation Monte Carlo

SAMC learns a tabulated bias for the [shared target](target.md). Unlike Wang–Landau,
its per-visit gain decreases without a histogram-flatness schedule.
See [stochastic approximation](https://en.wikipedia.org/wiki/Stochastic_approximation) on Wikipedia.

```@example samc
using Random, Distributions, MonteCarloX, StatsBase, Plots

prior = Normal(0, 1)
logtarget(x) = logpdf(prior, x) - (x^2 - 1)^2 / 2
edges = -3.0:0.1:3.0
rng = Xoshiro(42)
bias = SAMCEnsemble(:x, edges; t0 = 1000, ζ = 1, boundary = NegInfBoundary())
target = FunctionLogWeight(:x, logtarget)
sampler = MetropolisSampler(rng, target + bias)

function walk!(sampler, x, n)
    samples = Float64[]
    for _ in 1:n
        proposed = x + 0.4 * randn(sampler.rng)
        accept!(sampler, (x = x => proposed,)) && (x = proposed)
        push!(samples, x)
    end
    return x, samples
end
x, _ = walk!(sampler, 0.0, 200_000)
frozen = BinnedLogWeight(:x, deepcopy(table(bias)))
production = MetropolisSampler(rng, target + frozen)
x, samples = walk!(production, x, 60_000)

source(x) = logtarget(x) + logweight(frozen, x)
iw = reweight(samples, source => logtarget)
h = StatsBase.normalize(fit(Histogram, samples, weights(iw), edges); mode = :pdf)
centers = collect(edges[1:end-1] .+ step(edges) / 2)
reference = exp.(logtarget.(centers))
reference ./= sum(reference) * step(edges)
plot(centers, h.weights; label = "reweighted", xlabel = "x", ylabel = "density")
plot!(centers, reference; label = "target", linewidth = 2)
```

The fixed adaptation length is illustrative, not a convergence test. The bounded
table restricts production to `[-3, 3]`, so the result is conditional on that interval.
