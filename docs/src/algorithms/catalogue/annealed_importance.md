# Annealed importance sampling

Move each independent particle through intermediate distributions between the
[prior and posterior](target.md). Accumulate the change in log-weight at each
stage, then apply an MCMC transition that leaves the new distribution invariant.
See [importance sampling](https://en.wikipedia.org/wiki/Importance_sampling) on Wikipedia.

```@example ais
using Random, Distributions, MonteCarloX, StatsBase, Plots

prior = Normal(0, 1)
loglikelihood(x) = -(x^2 - 1)^2 / 2
logtarget(x, r) = logpdf(prior, x) + r * loglikelihood(x)

function annealed_draws(n = 10_000)
    rng = Xoshiro(42)
    rs = range(0.0, 1.0; length = 21)
    samples, logweights = Float64[], Float64[]
    for _ in 1:n
        x = rand(rng, prior)
        logw = 0.0
        for i in 2:length(rs)
            logw += (rs[i] - rs[i-1]) * loglikelihood(x)
            sampler = MetropolisSampler(rng, x -> logtarget(x, rs[i]))
            for _ in 1:5
                proposed = x + 0.5 * randn(rng)
                accept!(sampler, x => proposed) && (x = proposed)
            end
        end
        push!(samples, x)
        push!(logweights, logw)
    end
    return samples, logweights
end
samples, logweights = annealed_draws()
iw = weights(exp.(logweights .- maximum(logweights)))
edges = -2.0:0.1:2.0
centers = collect(edges[1:end-1] .+ step(edges) / 2)
h = StatsBase.normalize(fit(Histogram, samples, iw, edges); mode = :pdf)
reference = exp.(logtarget.(centers, 1))
reference ./= sum(reference) * step(edges)
plot(centers, h.weights; label = "annealed importance", xlabel = "x", ylabel = "density")
plot!(centers, reference; label = "target", linewidth = 2)
```

The final draws are weighted, not independent posterior draws. The histogram and
reference are normalized on the plotted interval.
