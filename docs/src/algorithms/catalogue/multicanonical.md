# Multicanonical sampling

Add a tabulated bias to the [two-peak target](target.md) and learn it from
successive histograms. The fixed target remains part of the sampling weight.
See [multicanonical ensemble](https://en.wikipedia.org/wiki/Multicanonical_ensemble) on Wikipedia.

```@example muca
using Random, Distributions, MonteCarloX, StatsBase, Plots

prior = Normal(0, 1)
logtarget(x) = logpdf(prior, x) - (x^2 - 1)^2 / 2
edges = -3.0:0.1:3.0
rng = Xoshiro(42)
bias = MulticanonicalEnsemble(:x, edges)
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
for _ in 1:10
    global x
    reset!(bias)
    x, _ = walk!(sampler, x, 30_000)
    adapt!(bias; mode = :simple)
end
```

These are illustrative fixed-length iterations, not a convergence test. Check histogram
coverage and convergence in a real calculation. Freeze the log-weight before production:
the adaptive object would otherwise continue recording visits.

```@example muca
frozen = BinnedLogWeight(bias)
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

## Updating the weights

`adapt!` reshapes the bias from the recorded histogram, in one of two ways.

`mode = :simple` (Berg & Neuhaus, 1992) subtracts the log-histogram bin by bin,

```math
\ln W_k \;\longrightarrow\; \ln W_k - \ln H_k ,
```

so every iteration starts over from the counts just recorded and what earlier runs established
is discarded.

`mode = :recursive` (Berg, J. Stat. Phys. 82, 323, 1996; Janke, Physica A 254, 164, 1998;
Zierenberg, Dissertation, Universität Leipzig, 2016, §5.4.2) keeps it. It works on the slopes between adjacent
bins, ``\Delta_k = \ln W_{k+1} - \ln W_k``, and for each pair of bins that were both visited it

1. estimates the slope as the simple update would,
   ```math
   \Delta_k^{\mathrm{est}} = \ln\frac{W_{k+1}}{H_{k+1}} - \ln\frac{W_k}{H_k} ,
   ```
2. weights that estimate by the statistics behind it, the harmonic mean of the two counts,
   ```math
   w_k = \frac{H_k H_{k+1}}{H_k + H_{k+1}} ,
   ```
3. averages it into the running estimate,
   ```math
   \Delta_k \;\longrightarrow\;
     \frac{w_k^{\mathrm{old}} \Delta_k^{\mathrm{old}} + w_k \Delta_k^{\mathrm{est}}}
          {w_k^{\mathrm{old}} + w_k} ,
   ```

and integrates the slopes back into the weight. The accumulated weight grows from iteration to
iteration, so a region that has already converged is barely moved by a short new run, while one
reached for the first time is set by whatever statistics reach it.

The bin boundaries restrict this run to `[-3, 3]`, so its reweighted result is the
posterior conditioned on that interval. See [log-weights](../targets.md#Log-weights) for the
batch update and the [application](../../generated/muca_Ising2D.md) for a physical model.
