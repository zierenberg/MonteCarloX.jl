# Wang–Landau sampling

As in [multicanonical sampling](multicanonical.md), add a tabulated bias to the
[two-peak target](target.md). Here the bias changes on every visit; the modification
factor is reduced between iterations. The gain is its logarithm, `log(f)`.
See [Wang–Landau algorithm](https://en.wikipedia.org/wiki/Wang_and_Landau_algorithm) on Wikipedia.

```@example wanglandau
using Random, Distributions, MonteCarloX, StatsBase, Plots

prior = Normal(0, 1)
logtarget(x) = logpdf(prior, x) - (x^2 - 1)^2 / 2
edges = -3.0:0.1:3.0
rng = Xoshiro(42)
bias = WangLandauEnsemble(:x, edges; logf = 0.1, boundary = NegInfBoundary())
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

x = -2.0
for _ in 1:9
    global x
    reset!(bias)
    x, _ = walk!(sampler, x, 30_000)
    update_gain!(bias)
end
```

Fixed-length iterations make the example compact; they are not a convergence
criterion. In practice, check that all relevant bins are sufficiently visited and
the histogram is flat before reducing the modification factor.

```@example wanglandau
frozen = BinnedLogWeight(:x, deepcopy(table(bias)))
production = MetropolisSampler(rng, target + frozen)
x, samples = walk!(production, x, 60_000)

source(x) = logtarget(x) + logweight(frozen, x)
iw = reweight(samples, source => logtarget)
counts = fit(Histogram, samples, weights(iw), edges)
posterior = StatsBase.normalize(counts; mode = :pdf)
centers = collect(edges[1:end-1] .+ step(edges) / 2)

grid = range(-3, 3; length = 601)
reference = exp.(logtarget.(grid))
reference ./= sum(reference) * step(grid)
p1 = histogram(samples; bins = edges, normalize = :pdf, label = "biased",
               xlabel = "x", ylabel = "density")
p2 = plot(centers, posterior.weights; label = "reweighted", xlabel = "x", ylabel = "density")
plot!(p2, grid, reference; label = "target", linewidth = 2)
plot(p1, p2; layout = (2, 1), size = (700, 600))
```

The bounded table restricts the result to `[-3, 3]`. The second plot removes the
frozen bias and estimates the posterior conditional on that interval. See
[log-weights](../logweights.md) for the adaptation rule and the
[application](../../generated/wl_Ising2D.md) for a physical model.
