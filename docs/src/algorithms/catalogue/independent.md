# Independent sampling

The [shared problem](target.md) starts with a Gaussian prior and adds a likelihood
with two peaks. Each method here draws independently from the prior; they differ in
how those draws are used.

```@example independent
using Random, Distributions, MonteCarloX, StatsBase, Plots

rng = Xoshiro(42)
prior = Normal(0, 1)
loglikelihood(x) = -(x^2 - 1)^2 / 2
logtarget(x) = logpdf(prior, x) + loglikelihood(x)
grid = range(-4, 4; length = 801)
reference = exp.(logtarget.(grid))
reference ./= sum(reference) * step(grid)
```

## Direct sampling

The prior itself can be sampled directly. It is not the posterior.
See [Monte Carlo method](https://en.wikipedia.org/wiki/Monte_Carlo_method) on Wikipedia.

```@example independent
direct = rand(rng, prior, 100_000)
histogram(direct; normalize = :pdf, bins = 100, label = "prior draws",
          xlabel = "x", ylabel = "density")
plot!(grid, pdf.(prior, grid); label = "prior", linewidth = 2)
```

## Importance sampling

Keep all prior draws and weight them by the likelihood. Low effective sample size
signals that few draws carry most of the weight.
See [importance sampling](https://en.wikipedia.org/wiki/Importance_sampling) on Wikipedia.

```@example independent
sampler = ImportanceSampling(rng, prior => logtarget)
xs, iw = sample!(sampler, 100_000)
edges = -4.0:0.1:4.0
centers = collect(edges[1:end-1] .+ step(edges) / 2)
h = fit(Histogram, xs, weights(iw), edges)
h = StatsBase.normalize(h; mode = :pdf)
plot(centers, h.weights; label = "weighted samples", xlabel = "x", ylabel = "density")
plot!(grid, reference; label = "posterior", linewidth = 2)
```

## Rejection sampling

The likelihood factor is at most one, so `p(x) ≤ q(x)` for the unnormalized target
`p` and proposal `q = prior`. Thus the global envelope is `M = 1`, or `logM = 0`.
Unlike importance sampling, this retains only accepted draws.
See [rejection sampling](https://en.wikipedia.org/wiki/Rejection_sampling) on Wikipedia.

```@example independent
sampler = RejectionSampling(rng, prior => logtarget; logM = 0.0)
accepted = sample!(sampler, 100_000)
histogram(accepted; normalize = :pdf, bins = 80, label = "accepted draws",
          xlabel = "x", ylabel = "density")
plot!(grid, reference; label = "posterior", linewidth = 2)
```

The reference and weighted histogram are normalized on the plotted interval.
The rejection sampler instead targets the full posterior.
