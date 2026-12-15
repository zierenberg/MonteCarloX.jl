# Infrastructure

The [algorithms](../algorithms/index.md) make the sampling decision. Infrastructure is
everything around it: recording what happened, judging whether to believe it, putting an error
bar on it, reusing it for a different ensemble, and surviving a dead cluster node.

| Concern | Page | Core question |
|---|---|---|
| record observables on a schedule | [Measurements](measurements.md) | what did the chain do? |
| judge the result | [Diagnostics](diagnostics.md) | should I believe it? |
| put an error bar on it | [Error analysis](error_analysis.md) | how well do I know it? |
| reuse samples in another ensemble | [Reweighting](reweighting.md) | what else can these samples tell me? |
| survive an interruption | [Checkpointing](checkpointing.md) | can this run resume? |
| bin a coordinate | [Binned data](binned.md) | where do tables and histograms live? |

**All of it is optional.** MonteCarloX samplers neither require nor know about any of these:
a `push!` into your own vector measures just as well, and nothing in the sampler interface
reaches for a schedule, a checkpoint, or a diagnostic. These are conveniences that earn their
place when several observables share a clock, when a trace has to be grouped by its source,
or when a run is long enough that losing it hurts.

## Randomness

Every sampler takes an explicit `AbstractRNG` as its first argument. There is no global
stream and nothing reaches for `Random.default_rng()` behind your back, which has three
consequences worth stating:

```julia
mcmc = MetropolisSampler(Xoshiro(42), BoltzmannEnsemble(β = 0.44))
```

- **Switching generator is a one-line change.** `Xoshiro` is the modern default; use
  `MersenneTwister` when reproducing older results.
- **Each member gets its own.** In a [`Population`](@ref), seed per member
  (`Xoshiro(seed + i)`) so replicas are independent, and so a run reproduces regardless of
  how members are distributed over threads or ranks.
- **The stream is part of the state.** The RNG lives inside the sampler, so
  [checkpointing](checkpointing.md) the sampler resumes the stream rather than replaying it.

### Mutable random numbers — experimental

[`MutableRandomNumbers`](@ref) is an `AbstractRNG` backed by a *stored, indexable* vector of
draws rather than a generating state. The numbers can be read and overwritten like an array,
and [`reset!`](@ref) rewinds the stream so a perturbed sequence can be replayed:

```julia
rng = MutableRandomNumbers(Xoshiro(1234), 100)   # :static — 100 draws, then it errors
rand(rng, 2)
rng[3] = 0.2                                     # overwrite one draw
reset!(rng)                                      # replay the modified sequence
```

In `:dynamic` mode the vector grows on demand instead of running out.

The intent is trajectory-level rare-event sampling of stochastic dynamics: addressing
individual draws lets a trajectory be perturbed, cloned, or branched at a chosen point rather
than only reseeded. **No sampler or example uses it yet.** It works with any sampler purely by
being an `AbstractRNG`, and it is documented here to record the direction, not because it is
part of the working toolkit. Treat the interface as unsettled.

## Numerically stable helpers

Everything that combines weights does so in **log space**: log-weights are added, never
exponentiated and multiplied, so a Boltzmann factor at low temperature or a likelihood over
many observations cannot overflow. Two internal helpers carry that convention, and they show
up in the reweighting and balance code:

- `MonteCarloX.log_sum` — `log(exp(a) + exp(b))` without forming either exponential, and its
  vector form, the running `logsumexp` behind [`ImportanceWeights`](@ref) and [`wham`](@ref).
- `MonteCarloX.logistic` — the stable sigmoid `σ(x) = 1/(1 + exp(-x))`, which is the
  [Glauber](../algorithms/catalogue/metropolis.md) acceptance probability.

## API reference

```@docs
MutableRandomNumbers
reset!(rng::MutableRandomNumbers, index::Int)
MonteCarloX.log_sum(a::Real, b::Real)
MonteCarloX.log_sum(values::AbstractVector{<:Real})
MonteCarloX.logistic
```
