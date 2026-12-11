```@meta
CurrentModule = MonteCarloX
```

# Log-weights and ensembles

A log-weight scores a configuration up to an additive constant. Samplers use
differences of log-weights, so the normalization is unnecessary.

## Arbitrary log-weight function

Pass a callable returning a real **log-weight**, not a probability density. Use
`-Inf` for forbidden states; the initial state must have finite weight. For a
nonlinear weight, supply the old and proposed values:

```@example weights
using Random, MonteCarloX

logtarget(x) = -x^2 / 2
sampler = MetropolisSampler(Xoshiro(42), logtarget)
accept!(sampler, 0.0 => 1.0)
```

`FunctionLogWeight` names the observable, allowing the same decision to use a
named tuple:

```@example weights
lw = FunctionLogWeight(:x, logtarget)
sampler_named = MetropolisSampler(Xoshiro(42), lw)
accept!(sampler_named, (x = 0.0 => 1.0,))
```

Add log-weights with `+`; for multiple observables pass a named tuple to `accept!`.
A bare difference is sufficient only when every term on that observable is linear.
See [MCMC](markov_chain_monte_carlo.md).

## Physical ensembles

| Ensemble | Construction | Log-weight |
|---|---|---|
| Canonical | `BoltzmannEnsemble(; β)` | ``-\beta E`` |
| Microcanonical | `MicrocanonicalEnsemble(; E, ΔE)` | Zero inside the energy shell, `-Inf` outside |
| Grand canonical | `GrandCanonicalEnsemble(; β, μ)` | ``-\beta E + \beta\mu N`` |

### Canonical / Boltzmann

Supply `β` (or `beta`) or `T`, in units with ``k_\mathrm{B}=1``. The observable
defaults to `:E`; an optional first argument changes its name.

```@example weights
canonical = BoltzmannEnsemble(β = 0.4)
logweight(canonical, 5.0) # -2.0
```

### Microcanonical

The energy shell is `E ± ΔE`. Start inside it: moves outside are forbidden.

```@example weights
shell = MicrocanonicalEnsemble(E = 0.0, ΔE = 2.0)
(inside = logweight(shell, 1.0), outside = logweight(shell, 3.0))
```

### Grand canonical

The energy and particle-number terms use `:E` and `:N`. The ensemble supplies
only ``-\beta E+\beta\mu N``; the state-space measure and the update determine
any additional factors. For example, with equal insertion/deletion attempt
probabilities, uniform insertion in volume ``V``, and uniform deletion among
particles, insertion contributes ``\log V-\log(N+1)`` to the acceptance
log-ratio. Other conventions can place the factorial in the target measure
instead; do not count it twice.

```@example weights
grand = GrandCanonicalEnsemble(β = 0.4, μ = 1.0)
sampler_grand = MetropolisSampler(Xoshiro(43), grand)
V, N, ΔE = 2.0, 3, 1.0
accept!(sampler_grand, (E = ΔE, N = 1); correction = log(V) - log(N + 1))
```

## Adaptive ensembles

An adaptive ensemble combines a binned log-weight, a visit histogram, and an
update protocol. It may be the whole target or an added bias. Adaptation changes
the sampled distribution; freeze the learned log-weight for production and reweight to recover
the original target.

| Ensemble | Construction | Update |
|---|---|---|
| Multicanonical | `MulticanonicalEnsemble(bins)` | Batch histogram update |
| Wang–Landau | `WangLandauEnsemble(bins; logf)` | Per visit; reduce `logf` between iterations |
| SAMC | `SAMCEnsemble(bins; t0, ζ)` | Per visit with decreasing gain |

The following examples use a symmetric random walk. Every attempt records the
resulting position, including after rejection.

```@example weights
function walk(sampler, x, n)
    for _ in 1:n
        proposed = x + 0.2 * randn(sampler.rng)
        accept!(sampler, x => proposed) && (x = proposed)
    end
    return x
end
bins = -2.0:0.1:2.0
nothing # hide
```

### [Multicanonical ensemble](@id multicanonical-ensemble)

The weight stays fixed during each iteration. `adapt!` uses the recorded
histogram; `:simple` subtracts the logarithm of each nonzero count. The alternative
`:recursive` accumulates statistics for adjacent-bin weight differences.

```@example weights
muca = MulticanonicalEnsemble(bins)
set_values!(muca, x -> -0.4 * x)
extend!(muca, :low;  anchor = -1.0, slope = 0.0)
extend!(muca, :high; anchor = 1.0, slope = 0.0)
sampler_muca = MetropolisSampler(Xoshiro(44), muca)
x = walk(sampler_muca, 0.0, 10_000)
counts = Histogram(muca).weights
adapt!(muca; mode = :simple)
reset!(muca)
```

Here `set_values!` initializes the **entire** log-weight with a Boltzmann-shaped
log-weight; `extend!` writes linear tails within the existing bins, preserving
the anchor value. It does not add bins. `centers`, `values`, and
`sampled` inspect the log-weight and what was reached; `smooth!` smooths its slopes.
`flatness` measures how even the counts are over the bins the target allows — `indomain`,
the bins whose log-weight is finite — or over a `domain` you pass. Empty bins count, so
`:mean_over_min` gives `Inf` until every allowed bin has been reached. A model with gaps in
its spectrum sets those bins to `-Inf` and they drop out on their own.
Repeat sampling and updating until suitably converged. The example is one
iteration, not a convergence test. See the [complete example](catalogue/multicanonical.md).

With `MCXSpins`, the same ensemble learns weights as the Ising model proposes
spin flips. This is one short iteration:

```@example weights
using MCXSpins

ising = IsingSystem([8, 8]; J = 1)
init!(ising, :random; rng = Xoshiro(48))
ising_muca = MulticanonicalEnsemble(-128:4:128)
ising_alg = MetropolisSampler(Xoshiro(49), ising_muca)
for _ in 1:10_000
    spin_flip!(ising, ising_alg)
end
adapt!(ising_muca)
```

See the [full Ising multicanonical application](../generated/muca_Ising2D.md)
for repeated iterations and measurements.

### Wang–Landau ensemble

Each visit decreases the sampled bin's log-weight by `gain(wl) = log(f)`,
where `f` is the Wang–Landau modification factor. After sufficient coverage and
histogram flatness, reduce the gain and reset the histogram:

```@example weights
wl = WangLandauEnsemble(bins; logf = 0.1, boundary = NegInfBoundary())
sampler_wl = MetropolisSampler(Xoshiro(45), wl)
x_wl = walk(sampler_wl, 0.0, 10_000)
counts_wl = Histogram(wl).weights
adapt!(wl) # illustrative iteration; check coverage and flatness first
reset!(wl)
gain(wl)
```

The default boundary is `ErrorBoundary()`; this example explicitly rejects moves
outside the bins. `adapt!` also rebases sampled log-weights by default;
use `rebase = false` to leave them unchanged. See the [complete example](catalogue/wang_landau.md).

### Stochastic approximation Monte Carlo

SAMC updates each sampled bin with a gain that decreases on its own schedule. It
does not need histogram-flatness rounds or `adapt!`.

```@example weights
samc = SAMCEnsemble(bins; t0 = 1000, ζ = 1, boundary = NegInfBoundary())
sampler_samc = MetropolisSampler(Xoshiro(46), samc)
x_samc = walk(sampler_samc, 0.0, 10_000)
gain(samc)
```

### Freezing and helpers

Copy the adaptive term into a nonadaptive log-weight before production. When the adaptive
term was added to a target, retain the target and use the frozen term as its bias.

```@example weights
frozen = BinnedLogWeight(muca)
production = MetropolisSampler(Xoshiro(47), frozen)
```

`reset!` clears visit statistics, not the learned log-weight. Use `reweight` with the
actual production source and desired target to remove the bias.

## API reference

### Terms

```@docs
AbstractLogWeight
LinearLogWeight
BinnedLogWeight
BoxLogWeight
FunctionLogWeight
CompositeLogWeight
terms
obsname
observables
coef
validate
```

### Named ensembles

```@docs
BoltzmannEnsemble
MicrocanonicalEnsemble
GrandCanonicalEnsemble
```

### Sampling weights and adaptation

```@docs
islinear
logweight
logweight(lw::AbstractLogWeight)
AdaptiveLogWeight
isadaptive
record!
StatsBase.Histogram(lw::AdaptiveLogWeight)
MonteCarloX.histogram
sampled
indomain
domain
flatness
MulticanonicalEnsemble
WangLandauEnsemble
SAMCEnsemble
set_values!
adapt!
MonteCarloX.boundary_verb
gain
set_gain!
adapt!
extend!
smooth!
```
