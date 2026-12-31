# Gradient and adaptive MCMC

These methods sample the [shared target](target.md). The derivatives and proposals
are supplied by the caller; MonteCarloX handles the accept/reject decision.

```@example advanced
using Random, Distributions, MonteCarloX, Statistics, Plots

logtarget(x) = -x^2 / 2 - (x^2 - 1)^2 / 2
gradlogtarget(x) = x - 2x^3
grid = range(-2, 2; length = 401)
reference = exp.(logtarget.(grid))
reference ./= sum(reference) * step(grid)
```

## Adaptive Metropolis

Tune the random-walk scale toward a target acceptance rate with `AdaptiveStep`,
then freeze it before recording samples.
See [Metropolis–Hastings algorithm: tuning](https://en.wikipedia.org/wiki/Metropolis%E2%80%93Hastings_algorithm) on Wikipedia.

```@example advanced
function adaptive_metropolis()
    rng = Xoshiro(42)
    sampler = MetropolisSampler(rng, logtarget)
    step = AdaptiveStep(0.5; target = 0.44)
    x = 0.0
    for _ in 1:5_000
        proposed = x + step_size(step) * randn(rng)
        accepted = accept!(sampler, x => proposed)
        accepted && (x = proposed)
        adapt!(step, accepted)
    end
    scale = step_size(step)
    samples = Float64[]
    for _ in 1:20_000
        proposed = x + scale * randn(rng)
        accept!(sampler, x => proposed) && (x = proposed)
        push!(samples, x)
    end
    return samples
end
samples = adaptive_metropolis()
histogram(samples; bins = 80, normalize = :pdf, label = "adaptive warm-up",
          xlabel = "x", ylabel = "density")
plot!(grid, reference; label = "target", linewidth = 2)
```

`AdaptiveStep` tunes the proposal magnitude from acceptance feedback; it does not
learn a covariance matrix as in covariance-adaptive Metropolis.

## Hamiltonian Monte Carlo

Also called hybrid Monte Carlo. Draw a momentum, integrate Hamiltonian dynamics
with leapfrog, and correct the numerical integration error with a Metropolis decision.
See [Hamiltonian Monte Carlo](https://en.wikipedia.org/wiki/Hamiltonian_Monte_Carlo) on Wikipedia.

```@example advanced
function hmc(n = 20_000; ϵ = 0.15, L = 10)
    rng = Xoshiro(43)
    sampler = MetropolisSampler(rng, logtarget)
    x = 0.0
    samples = Float64[]
    for _ in 1:n
        momentum = randn(rng)
        proposed, p = x, momentum + ϵ * gradlogtarget(x) / 2
        for i in 1:L
            proposed += ϵ * p
            p += (i == L ? ϵ / 2 : ϵ) * gradlogtarget(proposed)
        end
        correction = (momentum^2 - p^2) / 2
        accept!(sampler, x => proposed; correction) && (x = proposed)
        push!(samples, x)
    end
    return samples
end
samples = hmc()
histogram(samples; bins = 80, normalize = :pdf, label = "HMC",
          xlabel = "x", ylabel = "density")
plot!(grid, reference; label = "target", linewidth = 2)
```

## Metropolis-adjusted Langevin algorithm

The gradient shifts the proposal, so include the reverse-to-forward proposal ratio.
See [Metropolis-adjusted Langevin algorithm](https://en.wikipedia.org/wiki/Metropolis-adjusted_Langevin_algorithm) on Wikipedia.

```@example advanced
function mala(n = 20_000; ϵ = 0.5)
    rng = Xoshiro(44)
    sampler = MetropolisSampler(rng, logtarget)
    x = 0.0
    samples = Float64[]
    for _ in 1:n
        forward = Normal(x + ϵ^2 * gradlogtarget(x) / 2, ϵ)
        proposed = rand(rng, forward)
        reverse = Normal(proposed + ϵ^2 * gradlogtarget(proposed) / 2, ϵ)
        correction = logpdf(reverse, x) - logpdf(forward, proposed)
        accept!(sampler, x => proposed; correction) && (x = proposed)
        push!(samples, x)
    end
    return samples
end
samples = mala()
histogram(samples; bins = 80, normalize = :pdf, label = "MALA",
          xlabel = "x", ylabel = "density")
plot!(grid, reference; label = "target", linewidth = 2)
```
