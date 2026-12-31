# Error analysis

A Monte Carlo number without an error bar is not a measurement. [Diagnostics](diagnostics.md)
ask whether to believe a run at all; this page is the next question — **what error bar does the
estimate carry?** It has exactly two answers, depending on the shape of the estimate:

| The estimate is | Its error is | Because |
|---|---|---|
| a **mean** of recorded samples | `sqrt(2 * autocorrelation_time(x)) * sem(x)` | closed form, correct up to the estimate of ``\tau_\mathrm{int}`` |
| **anything nonlinear** — a variance, a ratio, a cumulant, a fit | [`jackknife`](@ref) or [`bootstrap`](@ref) over blocks | no closed form, and the estimator is biased as well |

All three estimators take the same input — one list of blocks from [`block_samples`](@ref) —
and return the same thing:

```@example errshape
using Random, StatsBase, MonteCarloX # hide
E, f, rng = randn(Xoshiro(1), 20_000), bl -> mean(mean, bl), Xoshiro(2) # hide
bs = block_samples(E, 16 * ceil(Int, autocorrelation_time(E)))

(; estimate, stderror) = blocking(bs)              # the mean
(; estimate, stderror) = jackknife(f, bs)          # any smooth statistic
(; estimate, stderror) = bootstrap(f, rng, bs)     # the same by resampling
nothing # hide
```

The resampling pair carry a `naive` field as well — the statistic before bias correction — and
`bootstrap` keeps its `resamples`. [`blocking`](@ref) has no `naive` because it applies no
correction, and no `f` argument because it is the error of a **mean**: evaluating a nonlinear
statistic per block biases it by O(1/`blocksize`), which is what the jackknife exists to fix.

Nothing is computed for you, and nothing declares a run converged. The verdict stays with you.

## The mean of a correlated trace

Successive states of a Markov chain are correlated, so ``N`` recorded samples carry fewer than
``N`` samples' worth of information. [`autocorrelation_time`](@ref) estimates the integrated autocorrelation
time in the Sokal convention,

```math
\tau_\mathrm{int} = \frac{1}{2} + \sum_{t\ge 1} C(t),
```

with ``C(t)`` the normalized autocorrelation function of the trace. The standard error of the
mean is then

```math
\sigma_{\bar A} = \sqrt{\frac{2\,\tau_\mathrm{int}\,\mathrm{var}(A)}{N}}
               = \sqrt{2\,\tau_\mathrm{int}}\;\mathrm{sem}(A),
```

which is nothing but `StatsBase.sem` — the uncorrelated standard error — widened by the
correlation factor, and reduces to it exactly when the samples are independent
(``\tau_\mathrm{int} = 1/2``). **MonteCarloX provides no function for this**, because
`sqrt(2 * autocorrelation_time(x)) * sem(x)` is already the whole of it.

Writing `sem(x)` on its own does not widen an error bar, it shrinks it by
``\sqrt{2\tau_\mathrm{int}}`` — the dangerous direction. An Ising chain just below ``\beta_c``
makes the size of the effect concrete:

```@example err
using Random, StatsBase, MonteCarloX, MCXSpins

L, β = 16, 0.44
sys  = IsingSystem([L, L]); init!(sys, :random, rng = Xoshiro(42))
mcmc = MetropolisSampler(Xoshiro(42), BoltzmannEnsemble(β = β))

sweep!(sys, mcmc, n) = (for _ in 1:n, _ in 1:length(sys.spins); spin_flip!(sys, mcmc); end)

sweep!(sys, mcmc, 1_000)                       # thermalize, record nothing
obs = Measurements((E = energy,))
for _ in 1:20_000
    sweep!(sys, mcmc, 1)
    measure!(obs, sys)                         # one sample per sweep
end

E = data(obs, :E)
τ = autocorrelation_time(E)

(; autocorrelation_time    = round(τ; digits = 1),
   ess        = round(Int, ess(E)),
   mean_E     = round(mean(E); digits = 2),
   err_naive  = round(sem(E); digits = 2),                  # wrong by √(2τ)
   err        = round(sqrt(2τ) * sem(E); digits = 2))       # honest
```

Twenty thousand sweeps carry about five hundred independent energies, and the naive error bar
understates the real one roughly sixfold. Near a critical point this gap widens with system
size (critical slowing down), which is the entire motivation for
[flat-histogram methods](../algorithms/targets.md#Adaptive-log-weights),
[replica exchange](../algorithms/catalogue/replica_exchange.md), and non-local moves such as
the Wolff and Swendsen–Wang cluster updates `MCXSpins` provides.

**Units are whatever you recorded in.** The ``\tau_\mathrm{int}`` above is in sweeps because
`measure!` was called once per sweep. Measuring every tenth sweep divides it by ten and changes
nothing physical, so quote the measurement interval alongside it.

Short traces give noisy estimates; a trace shorter than roughly
``100\,\tau_\mathrm{int}`` should be treated as an order of magnitude, not a number. Passing a
vector of traces returns one estimate per trace, with `NaN` where a trace has fewer than
`min_points` samples — the form [`optimize_exchange_interval!`](@ref) consumes when tuning a
replica-exchange schedule.

## Blocking

The same error comes out of the blocks themselves, with no autocorrelation function at all.
Average the trace over contiguous blocks; if the blocks are longer than the correlation time
their means are independent, and the plain standard error of those block means is the error of
the full mean. That is [`blocking`](@ref), over blocks from [`block_samples`](@ref):

```@example err
k  = 16 * ceil(Int, τ)                      # ≳ 16 τ_int samples per block
bs = block_samples(E, k)

(; nblocks  = length(bs),
   naive    = round(sem(E);                 digits = 2),
   via_tau  = round(sqrt(2τ) * sem(E);      digits = 2),
   blocking = round(blocking(bs).stderror;  digits = 2))
```

Two routes with nothing in common, agreeing to about ten percent. Where they disagree by a
factor, the block length is too short or the trace is.

`blocking` **converges from below**, so doubling `blocksize` and watching the answer settle is
the direct test of a block length — the one thing every estimator on this page depends on and
none of them checks for you:

```@example err
ks = [1, 8, 32, 64, 128, 256, 512]

[ks  [length(E) ÷ k for k in ks]  round.([blocking(block_samples(E, k)).stderror for k in ks]; digits = 2)]
```

With one sample per block there is no averaging left to do and the result is exactly `sem(E)`,
the naive error. It climbs as the blocks decorrelate and flattens at a few hundred samples per
block.

**Read the plateau, not the longest block.** The second column is there because an error built
from ``g`` blocks carries roughly ``1/\sqrt{2g}`` of uncertainty of its own, so the tail of such
a sweep — a few dozen blocks — wanders by ten percent in either direction and can fall back
below the plateau it reached. A sweep still rising at the longest usable `k` has no plateau at
all: the trace is too short, and that last value is a lower bound.

`block_samples` drops a partial block, since a short block's mean carries more variance than the
others and `blocking` weights them equally — which is why `estimate` is the mean of the samples
the blocks cover rather than of the whole trace. The blocks are aligned to the **end** of the
trace, so those `length(E) % k` samples come off the front: residual thermalization bias decays
along a chain, so if some samples have to go, the oldest are the ones to lose. For the genuinely
unequal blocks that [`sort_samples`](@ref) produces, `blocking` refuses and the jackknife below
takes over.

Two functions cut a recorded trace, on different keys: [`block_samples`](@ref) by position, into
equal blocks, and [`sort_samples`](@ref) by source, into one trace per label. `block_samples`
returns views into the trace; `sort_samples` has to copy, since one source's samples are
scattered through it.

## Nonlinear statistics: the jackknife

A specific heat, a susceptibility, a Binder cumulant, a ratio of reweighted averages, a fitted
parameter — none of these is a mean of recorded samples, and the formula above does not apply
to any of them. The error of ``f(\langle A\rangle)`` is not ``f`` of the error of
``\langle A\rangle``, and on top of that the estimator is **biased**: averaging a nonlinear
function does not commute with the function.

[`jackknife`](@ref) handles both at once. It re-evaluates the statistic with one block of
samples left out at a time and reads the bias and the error off the spread of those
leave-one-out values — over the same blocks, at the length the blocking check above justified:

```@example err
N = L^2                                            # `bs` is the block list from above

cv = jackknife(bs) do blocks                       # Cv = β² (⟨E²⟩ - ⟨E⟩²) / N
    Ē  = mean(mean, blocks)
    E² = mean(b -> mean(abs2, b), blocks)
    β^2 * (E² - Ē^2) / N
end

(; blocksize = k,
   naive     = round(cv.naive;    digits = 4),
   estimate  = round(cv.estimate; digits = 4),
   stderror  = round(cv.stderror; digits = 4))
```

Three numbers come back, and the pair `naive`/`estimate` is as informative as the error itself:
`naive` is the statistic on all the data, `estimate` is bias-corrected, and a gap between them
that is **large compared to `stderror`** means the statistic is biased at this sample size and
the corrected value is the one to quote. Here the gap is a twentieth of the error bar, so the
specific heat is unbiased at twenty thousand sweeps — which is worth knowing, not assuming.

Blocks of **unequal length** are what sets the jackknife apart from `blocking`, which refuses
them. The estimator is the delete-``m_j`` jackknife of Busing et al.: each deleted block
is weighted by its share ``h_j = \sum_k m_k / m_j`` of the samples, and the formula reduces
exactly to the textbook delete-1 one when all blocks are equally long. So the label-grouped
samples from [`sort_samples`](@ref) — where a replica-exchange run visits each schedule rung a
different number of times — go in as they are, with no padding and no filtering. Write the
statistic sample-weighted there (`sum(sum, blocks) / sum(length, blocks)` rather than
`mean(mean, blocks)`) so each block counts for what it holds.

Several observables block together by zipping their blocks, so each deletable unit is a tuple
of aligned views:

```@example errshape
M, k = randn(Xoshiro(3), 20_000), 320 # hide
paired = collect(zip(block_samples(E, k), block_samples(M, k)))
jackknife(paired) do blocks
    mean(mean(e) for (e, _) in blocks) / mean(mean(m) for (_, m) in blocks)
end
```

`f` may also return an array rather than a scalar — a whole binned curve, say — and `estimate`
and `stderror` then come back with the shape of `naive`.

## Bootstrap

[`bootstrap`](@ref) answers the same question by drawing block collections **with replacement**
instead of deleting one at a time, and on a smooth statistic the two agree:

```@example err
bt = bootstrap(Xoshiro(1), bs, 2_000) do blocks
    Ē  = mean(mean, blocks)
    E² = mean(b -> mean(abs2, b), blocks)
    β^2 * (E² - Ē^2) / N
end

(; jackknife = round(cv.stderror; digits = 4),
   bootstrap = round(bt.stderror; digits = 4))
```

**Prefer the jackknife** where it applies: it is deterministic, needs `g` rather than
`nresample` evaluations of `f`, and carries the delete-``m_j`` weighting that makes unequal
blocks exact. The bootstrap earns its place in two cases the jackknife cannot serve:

- **Order statistics.** A median or a quantile moves in jumps when a block is deleted, so the
  jackknife is not even consistent for it. The bootstrap is.
- **A full sampling distribution** rather than a standard error. `bt.resamples` holds every
  resampled value, so `quantile(bt.resamples, (0.025, 0.975))` gives a percentile interval
  that need not be symmetric.

The `rng` is explicit and comes first, as everywhere in MonteCarloX, so a reported error bar is
reproducible. Whole blocks are drawn, so with unequal block lengths the resampled total sample
count varies and the statistic must weight by what it is handed — the same `sum(sum, blocks) /
sum(length, blocks)` discipline as above, and a stronger requirement here than for the
jackknife.

## Choosing the block length

Both estimators rest on the same assumption — **the blocks are independent** — and both fail
the same way when they are not: silently, with an error bar that is too small by roughly
``\sqrt{2\tau_\mathrm{int}}``. Passing a raw correlated trace as "blocks" of one sample each is
the worst case and looks perfectly healthy.

The two ways of going wrong pull against each other:

| Blocks too short | Blocks too few |
|---|---|
| still correlated → error underestimated | error on the error ``\approx 1/\sqrt{2g}`` |
| the dangerous failure: silent and confident | the visible failure: a noisy error bar |

A block length of ``\gtrsim 10\,\tau_\mathrm{int}`` with at least ~20 blocks is the usual
compromise, which is why the examples above use `16 * ceil(Int, τ)`. Check the dangerous
direction by **doubling the block length**: a stable error bar means the blocks were already
long enough, and a rising one means they were not. Run that check on the mean first with
[`blocking`](@ref) — it costs nothing and needs no resampling.

## API reference

### The mean

```@docs
autocorrelation_time
sort_samples
block_samples
blocking
```

### Resampling

```@docs
jackknife
bootstrap
```
