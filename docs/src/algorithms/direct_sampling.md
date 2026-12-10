# Direct sampling

In general, Monte Carlo methods are employed to estimate some expectation ``\langle f\rangle_p = \int f(x)\,p(x)\,dx``
given a *target* distribution ``p``.
Often, however, it is not possible to draw samples directly from `p` but require another *source* distribution ``q``. 
How we obtain samples from this source and how we process them roughly categorizes Monte Carlo methods.

| strategy   | source vs. target | what do to with the sample                  |
|:-----------|:------------------|:--------------------------------------------|
| simple     | ``q = p``         | keep with weight ``1``                      |
| importance | ``q \neq p``      | keep with weight ``w = p/q``                |
| rejection  | ``q \neq p``      | keep with prob. ``p/(Mq)``, else reject.    |

For independent proposal sampling, MonteCarloX provides `ImportanceSampling` and
`RejectionSampling`. Both use `sample!(sampler, n)` for `n` proposal attempts.
Understanding how MonteCarloX works for simple sampling still provides a good basis to understand MonteCarloX for (advanced) Markov-Chain Monte Carlo and kinetic Monte Carlo methods.

```@example basic
using MonteCarloX, Distributions, StatsBase, Random
rng = Xoshiro(2026)
nothing # hide
```

## Simple sampling

When the target can be sampled directly, the estimator is just the sample mean (Monte Carlo X is not needed).

```@example basic
p  = Normal(1.0, 0.7)
xs = rand(rng, p, 100_000)
(mean = mean(xs), std = std(xs))
```

## Importance sampling

Usually the interesting targets are easy to *evaluate* but hard to *sample*. 
For example, if our target is ``p(x) \propto e^{-x^4/4}`` then we have no analytical Distribution to sample from. 
Instead, we can draw from a convenient ``q`` and correct each draw by the density ratio. 
With [`reweight`](@ref) we can construct these importance weights in a numerically safe way: It constructs an object that stores one *log* weight per sample, ``g_i = \log p(x_i) - \log q(x_i)`` thereby avoiding overflows.
We can then safely use `StatsBase.weights(iw)` to turn them into `AnalyticWeights`.

```@example basic
q       = Normal(0.0, 1.5)
logp(x) = -x^4 / 4                       # the target, up to its unknown normalization
sampler     = ImportanceSampling(rng, q => logp)
xs, iw  = sample!(sampler, 100_000)          # n proposals and n log weights
(mean = mean(xs, weights(iw)), var = var(xs, weights(iw)))
```

MonteCarloX offers additional methods to derive information from these importance weights. 
- [`ess`](@ref) measures importance-weight concentration, not independence.
If `ess(iw) \ll length(xs)`, it warns of poor effective overlap in the observed draws.
- [`log_normalization`](@ref) estimates ``\log(Z_p/Z_q)``. When the source distribution ``q`` is normalized, this reduces to ``\log Z_p`` itself, the quantity importance sampling is often used to estimate, such as Bayesian evidence or statistical-mechanical partition functions.

<br><br>

```@example basic
(ess = round(Int, ess(iw)), logZ = log_normalization(iw))
```

## Rejection sampling

[`RejectionSampling`](@ref), see also the [wikipedia article](https://en.wikipedia.org/wiki/Rejection_sampling), aims to obtain true samples from ``p`` by keeping samples from ``q`` with a proper probability.
Since the probablity needs to be smaller than 1, we cannot work with the simple point-wise ratio between the two distributions. 
Instead, we construct an envelope using a constant `M` so that ``p(x) \le M\,q(x)`` everywhere.
Then we accept a sample ``x\sim q`` with probability ``p(x)/(M q(x))``.
The simplest application of this is to sample the area under a curve `f(x)`.
Importantly, it foreshadows the famous [`MetropolisSampler`](@ref), however, with independent samples.

```@example basic
σ = std(q)
logM = log(sqrt(2π) * σ) + 1 / (4σ^4)    # global maximum of logp - logpdf(q)
sampler = RejectionSampling(rng, q => logp; logM)
samples = sample!(sampler, 100_000)           # 100,000 attempts; fewer accepted draws
(mean = mean(samples), std = std(samples))
```

The bound must hold globally, including the tails. Each sampled candidate is checked, but
passing those checks does not prove a global bound. 

How many samples we accept can be read out with [`acceptance_rate`](@ref), which yields ``Z_p/M`` and is the counterpart to  ``\log Z_p`` from importance weights above.

```@example basic
acceptance_rate(sampler)
```

## API reference

```@docs
RejectionSampling
```
