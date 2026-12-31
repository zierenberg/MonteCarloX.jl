# Reweighting

Reweighting reuses **one** set of samples to estimate observables in **many** ensembles.
If we drew ``x_i`` from a source distribution ``q`` but want expectations under a target
``p``, we do not resample — we attach a weight ``w_i = p(x_i)/q(x_i)`` to each draw. This
is the same importance-sampling identity behind
[independent samplers](../algorithms/samplers.md#Independent-Monte-Carlo), used
here deliberately to move *between* ensembles: canonical simulations reweighted to nearby
temperatures (Ferrenberg–Swendsen), or a flat
[multicanonical](../algorithms/targets.md#multicanonical-ensemble) run
reweighted to any ``\beta``.

MonteCarloX forms the weights in log space and returns an [`ImportanceWeights`](@ref)
object; `StatsBase.weights(iw)` exposes them as StatsBase weights for weighted statistics,
[`ess`](@ref) reports how many effective independent samples remain, and
[`log_normalization`](@ref) estimates ``\log(Z_p/Z_q)`` — the free-energy difference
between the two ensembles.

## One sample set, a family of ensembles

Draw ``x`` once from ``q = \mathcal N(0,1)`` and reweight to the exponentially *tilted*
targets ``p_a(x) \propto q(x)\,e^{a x}`` — which are just ``\mathcal N(a,1)``. A single
sample set yields ``\langle x\rangle_{p_a}`` and the free energy for every ``a``, with
exact checks ``\langle x\rangle = a`` and ``\log(Z_{p_a}/Z_q) = a^2/2``.

```@example rw
using MonteCarloX, Distributions, StatsBase, Random
rng = Xoshiro(1)
q   = Normal(0, 1)
xs  = rand(rng, q, 200_000)

tilt(a) = x -> logpdf(q, x) + a * x        # target ∝ q(x)·e^{ax}  =  Normal(a, 1)

map([0.0, 1.0, 2.0, 3.0]) do a
    iw = reweight(xs, q => tilt(a))        # source = q, target = tilted density
    (; a,
       mean_x = round(mean(xs, weights(iw)); digits = 3),   # exact: a
       logZ   = round(log_normalization(iw); digits = 3),   # exact: a²/2
       ess    = round(Int, ess(iw)))
end
```

The estimates track the exact values, but the effective sample size collapses as ``a``
grows: the tilted target lives in the tail of ``q``, where few draws land. That collapse
is the signal to *generate* samples where the target has weight instead of reweighting
from afar — the job of importance-sampled
[Metropolis](../algorithms/samplers.md#Acceptance-based-MCMC)
or a flat [multicanonical](../algorithms/targets.md#multicanonical-ensemble) run, which a
single pass can then reweight to the whole family at once.

Note that `ess` here means **weight concentration**, not autocorrelation — the two senses of
the name are set out under [Diagnostics](diagnostics.md#Effective-sample-size). Reweighting a
*chain's* samples inherits that chain's autocorrelation on top of the weight collapse.

## Source and target

`source` and `target` may be `Distributions`, [`AbstractLogWeight`](@ref)s, or bare callables
— callables must return log-weights, not densities. Ensemble pairs read in flow order,
source → target:

```@example rw
using Random, StatsBase, MonteCarloX # hide
energies = randn(Xoshiro(1), 1_000) .* 10 .- 100 # hide
reweight(energies, BoltzmannEnsemble(β = 0.40) => BoltzmannEnsemble(β = 0.44))
```

With no target the source bias is simply **stripped**, `wᵢ ∝ exp(-logweight(source, argᵢ))`,
which recovers the unbiased density — the density of states from a multicanonical run:

```@setup rwmuca
using Random, StatsBase, MonteCarloX
muca_weight = MulticanonicalEnsemble(-3.0:0.5:3.0)
coordinates = randn(Xoshiro(1), 500)
```

```@example rwmuca
iw = reweight(coordinates, muca_weight)
nothing # hide
```

The `args` are whatever coordinate the ensembles' `logweight` consumes: energies for a
[`BoltzmannEnsemble`](@ref), the reaction coordinate for a multicanonical weight. A binned
log-density reweights per bin instead of per sample, which is how an exact or estimated
log-DOS turns into a canonical distribution at any ``\beta``:

```@setup rwdos
using Random, StatsBase, MonteCarloX
β = 1.0
U(x) = x^4 / 4 - x^2 / 2                        # two wells at ±1
grid  = range(-2.0, 2.0; length = 400_001)      # g(E) is the x-measure per energy bin
Es    = U.(grid)
edges = range(minimum(Es), maximum(Es); length = 41)
counts = fit(BinnedObject, Es, edges)
logdos = BinnedObject(edges, 0.0)
values(logdos) .= log.(max.(values(counts), 1))
```

```@example rwdos
E      = centers(logdos)                      # `logdos` is a binned log-DOS, however obtained
P      = weights(reweight(logdos, -β .* E))   # P(E), sums to 1
mean_E = mean(E, P)
```

## Multiple histograms and WHAM

[`wham`](@ref) is the multiple-histogram extension of reweighting. WHAM means **weighted
histogram analysis method**: each histogram ``H_i(x)`` holds counts from a source with
unnormalized log-weight ``b_i(x) = \mathrm{logweight}(\mathrm{sources}[i], x)``. The shared
density ``g(x)`` and the source normalizations ``Z_i`` solve

```math
g(x) = \frac{\sum_i H_i(x)}{\sum_i N_i\exp[b_i(x)-\log Z_i]},
\qquad
Z_i = \sum_x g(x)\exp[b_i(x)],
```

which MonteCarloX iterates to self-consistency in log space. The ``\log Z_i`` are **fitted**
nuisance normalizations — nothing has to be supplied or manually matched between histograms.

```@setup wham3
using Random, StatsBase, MonteCarloX
mutable struct Position
    x :: Float64
end
U(x) = x^4 / 4 - x^2 / 2
energy(p::Position) = U(p.x)
bins  = range(-0.3, 1.2; length = 31)
betas = [0.5, 1.0, 2.0]
n     = length(betas)

function trace_at(b, seed)
    sys = Position(1.0)
    mcmc = MetropolisSampler(Xoshiro(seed), BoltzmannEnsemble(β = b))
    h = fit(BinnedObject, Float64[], bins)
    for _ in 1:20_000
        x′ = sys.x + 0.4 * randn(mcmc.rng)
        accept!(mcmc, energy(sys) => U(x′)) && (sys.x = x′)
        push!(h, energy(sys))
    end
    return h
end

histograms = [trace_at(b, 10i) for (i, b) in enumerate(betas)]
sources    = [BoltzmannEnsemble(β = b) for b in betas]
source_1, source_2, source_3 = sources

obs = [Measurements((E = energy,); labeltype = Int) for _ in 1:n]
for (k, b) in enumerate(betas)
    sys = Position(1.0)
    mcmc = MetropolisSampler(Xoshiro(100k), BoltzmannEnsemble(β = b))
    for s in 1:5_000
        x′ = sys.x + 0.4 * randn(mcmc.rng)
        accept!(mcmc, energy(sys) => U(x′)) && (sys.x = x′)
        measure!(obs[k], sys; label = k)
    end
end
```

```@example wham3
x, log_g = wham(histograms, [source_1, source_2, source_3])
x, log_g = wham(histograms, [BoltzmannEnsemble(β = β) for β in betas])     # a β schedule
x, log_g = wham([fit(BinnedObject, g, bins) for g in sort_samples(obs, :E, n)], sources)
```

By default (`n_iters = :auto`) the iteration stops once no ``\log Z_i`` moves by more than
`tol = 1e-8` in one pass, capped at `max_iters`; hitting the cap first warns rather than
returning a silently under-converged answer. A fixed integer `n_iters` runs exactly that many
iterations instead — convenient for a reproducible benchmark, but it can under-converge
without saying so when the fitted ``\log Z_i`` spread is large (a deep low-temperature tail,
say). `return_logz = true` returns the fitted constants alongside the density.

The sources need not be Boltzmann: any [`AbstractLogWeight`](@ref) or callable that
[`reweight`](@ref) accepts defines a biased source. The histograms must be one-dimensional
and non-empty, and must sit on **one shared grid** — but they may cover different *slices*
of it, which is what lets windowed [Wang–Landau](../algorithms/catalogue/wang_landau.md) runs
be combined with no padding: outside its own slice a source has no counts and ``-\infty``
bias, so it drops out of both sums by itself. Bins no histogram ever visited are omitted from
the result, and the returned `log_g` is normalized only up to the unavoidable additive
constant.

Poor overlap between neighbouring histograms, rather than the iteration count, is the usual
reason a WHAM estimate goes wrong. Overlap is a property of the *schedule* that produced the
histograms, so it is fixed upstream — by a denser schedule or wider windows — not by iterating
longer.

## Extensions

Standard WHAM is a **nonparametric** estimate: one density value per observed bin, with no
imposed functional form. It could be regularized — penalizing the first or second differences
of the discrete log-density to stabilize sparsely sampled bins — or replaced by a flexible
approximator ``\log g(x;\theta)`` fitted to the same biased likelihood. Both belong at the
boundary between reweighting and inference, and both need care with positivity,
normalization, and extrapolation beyond the observed overlap. Histogram WHAM stays the
assumption-light baseline any such estimate should be checked against.

## API reference

```@docs
reweight
ImportanceWeights
StatsBase.weights(iw::ImportanceWeights)
ess(iw::ImportanceWeights)
log_normalization
wham(histograms::AbstractVector{<:BinnedObject}, sources::AbstractVector)
```
