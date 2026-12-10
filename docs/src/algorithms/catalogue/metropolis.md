# Metropolis, Metropolis–Hastings, and Glauber

These methods use the same [two-peak target](target.md) with different proposals
or acceptance rules.

## Metropolis

A symmetric random walk proposes a new position; Metropolis accepts or rejects it.
This example samples the [two-peak target](target.md), recording the current position
even after a rejection.
See [Metropolis–Hastings algorithm](https://en.wikipedia.org/wiki/Metropolis%E2%80%93Hastings_algorithm) on Wikipedia.

```@example metropolis
using Random, Distributions, MonteCarloX, Plots

prior = Normal(0, 1)
loglikelihood(x) = -(x^2 - 1)^2 / 2
logtarget(x) = logpdf(prior, x) + loglikelihood(x)

function metropolis_chain(n = 30_000)
    rng = Xoshiro(42)
    sampler = MetropolisSampler(rng, logtarget)
    x = -2.0
    samples = Float64[]
    for i in 1:n
        proposed = x + 0.4 * randn(rng)
        accept!(sampler, x => proposed) && (x = proposed)
        i > 1_000 && push!(samples, x)
    end
    return samples, acceptance_rate(sampler)
end
samples, rate = metropolis_chain()
```

The line is a numerically normalized reference, not a result of the chain.

```@example metropolis
grid = range(-4, 4; length = 801)
reference = exp.(logtarget.(grid))
reference ./= sum(reference) * step(grid)
histogram(samples; normalize = :pdf, bins = 80, label = "chain",
          xlabel = "x", ylabel = "density")
plot!(grid, reference; label = "target", linewidth = 2)
```

An accepted move is not necessarily a good global move: inspect the trace as well as
the acceptance rate. This target has only a shallow barrier; replica exchange is more
useful when barriers make transitions rare.

```@example metropolis
plot(samples; label = "x", xlabel = "iteration after warm-up", ylabel = "x",
     title = "acceptance rate = $(round(rate; digits = 2))")
```

Different symmetric proposal scales can be mixed without changing the target:
small moves explore locally, while occasional larger moves may help cross a barrier.
Large moves are not guaranteed to be accepted.

```@example metropolis
function mixed_chain(n = 30_000)
    rng = Xoshiro(43)
    sampler = MetropolisSampler(rng, logtarget)
    x = -2.0
    samples = Float64[]
    for i in 1:n
        scale = rand(rng) < 0.9 ? 0.4 : 2.0
        proposed = x + scale * randn(rng)
        accept!(sampler, x => proposed) && (x = proposed)
        i > 1_000 && push!(samples, x)
    end
    return samples
end
mixed_samples = mixed_chain()
histogram(mixed_samples; normalize = :pdf, bins = 80, label = "mixed proposals",
          xlabel = "x", ylabel = "density")
plot!(grid, reference; label = "target", linewidth = 2)
```

## [Metropolis–Hastings](@id catalogue-metropolis-hastings)

Propose from the prior independently of the current position. This proposal is
asymmetric in the Metropolis–Hastings sense: the reverse/forward proposal-density
ratio must be included.
See [Metropolis–Hastings algorithm](https://en.wikipedia.org/wiki/Metropolis%E2%80%93Hastings_algorithm) on Wikipedia.

```@example metropolis
function hastings_chain(n = 30_000)
    rng = Xoshiro(42)
    sampler = MetropolisHastingsSampler(rng, logtarget)
    x = -2.0
    samples = Float64[]
    for i in 1:n
        proposed = rand(rng, prior)
        correction = logpdf(prior, x) - logpdf(prior, proposed)
        accept!(sampler, x => proposed; correction) && (x = proposed)
        i > 1_000 && push!(samples, x)
    end
    return samples
end
samples = hastings_chain()
histogram(samples; normalize = :pdf, bins = 80, label = "chain",
          xlabel = "x", ylabel = "density")
plot!(grid, reference; label = "target", linewidth = 2)
```

## Glauber

Keep the symmetric local proposal but change the balance rule. Glauber (also called
Barker) uses `R / (1 + R)` instead of `min(1, R)` for the acceptance ratio `R`.
See [Glauber dynamics](https://en.wikipedia.org/wiki/Glauber_dynamics) on Wikipedia.

```@example metropolis
function glauber_chain(n = 30_000)
    rng = Xoshiro(42)
    sampler = GlauberSampler(rng, logtarget)
    x = -2.0
    samples = Float64[]
    for i in 1:n
        proposed = x + 0.4 * randn(rng)
        accept!(sampler, x => proposed) && (x = proposed)
        i > 1_000 && push!(samples, x)
    end
    return samples
end
samples = glauber_chain()
plot(samples; label = "x", xlabel = "iteration after warm-up", ylabel = "x")
```

Changing the balance rule does not remove the barrier. Always check equilibration
and mixing, especially for targets with higher barriers. See also the
[Ising application](../../generated/mcmc_Ising2D.md).
