# Diagnostics

[Measurements](measurements.md) record what a chain did. Diagnostics say whether to believe
it. Three questions, in the order they usually need asking:

| Question | Measure |
|---|---|
| Is the chain moving at all? | [`acceptance_rate`](@ref) |
| How much independent information is in the run? | [`autocorrelation_time`](@ref), [`ess`](@ref) |
| Has the chain found the whole target? | [`rhat`](@ref), [`Roundtrips`](@ref), [`flatness`](@ref) |

A fourth question — *what error bar does the estimate carry?* — follows from the same
``\tau_\mathrm{int}`` and has its own page: [Error analysis](error_analysis.md).

None of these is computed for you. A sampler counts its own accept/reject decisions, but
nothing inspects a trace, and nothing declares a run converged — the verdict stays with you.

## Acceptance

Every sampler counts its attempts; the accept family also counts its successes.

```@example diagshape
using Random, MonteCarloX # hide
mcmc = MetropolisSampler(Xoshiro(42), BoltzmannEnsemble(β = 0.44)) # hide
steps(mcmc)             # attempted updates (events, for a kinetic sampler)
accepted(mcmc)          # accepted moves
acceptance_rate(mcmc)   # accepted / steps, 0.0 before the first step
```

The rate is a *proposal* diagnostic, not a correctness one: both a near-zero and a near-one
rate sample the right distribution, just slowly. Too low and almost every proposal is thrown
away; too high and the proposal barely moves. For random-walk Metropolis the useful band is
around `0.234` in high dimension and `~0.44` in one dimension — the defaults
[`AdaptiveStep`](@ref) tunes towards. For a local spin flip the rate is set by the
temperature, not by a step size, and is read rather than tuned.

[`accepted`](@ref) refuses for samplers that select rather than judge —
[`GibbsSampler`](@ref) and [`KineticSampler`](@ref): every step takes a
candidate, so "acceptance" has no meaning and the accessor says so rather than returning a
number; use autocorrelation instead. [`ImportanceSampling`](@ref) keeps every proposal, so
`accepted == steps` and the rate is `1`. Under [`RejectionSampling`](@ref) the rate is not a
mixing diagnostic at all: it estimates ``Z_\text{target}/M``, the efficiency of the envelope.

## Autocorrelation and effective sample size

Successive states of a Markov chain are correlated, so ``N`` recorded samples carry fewer than
``N`` samples' worth of information. [`autocorrelation_time`](@ref) estimates the integrated autocorrelation
time in the Sokal convention, ``\tau_\mathrm{int} = \tfrac{1}{2} + \sum_{t\ge 1} C(t)``, and
[`ess`](@ref) turns it into the honest count of independent draws behind an estimate:

```@example diag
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

(; acceptance = round(acceptance_rate(mcmc); digits = 3),
   autocorrelation_time     = round(autocorrelation_time(E); digits = 1),
   samples     = length(E),
   ess         = round(Int, ess(E)))
```

Twenty thousand sweeps carry about five hundred independent energies. **The error bar that
follows from ``\tau_\mathrm{int}``** — and the blocking and resampling estimators that go with
it — is a question of its own, and lives on the [Error analysis](error_analysis.md) page.

`ess` answers "how many independent draws is this worth?", and MonteCarloX gives it two
distinct meanings depending on what you hand it:

| Call | Measures | Range |
|---|---|---|
| `ess(trace)` | autocorrelation: `length(trace) / 2τ_int` | ``\to N`` for an independent chain |
| `ess(iw)` on [`ImportanceWeights`](@ref) | weight concentration (Kish) | `1` (one sample dominates) to `N` (uniform) |

They are not interchangeable. The first says a chain decorrelates slowly; the second says a
[reweighting](reweighting.md) target lies too far from its source. A run can score well on one
and badly on the other, and the fix differs: longer or better-mixing chains for the first, a
closer source ensemble for the second.

## Several chains: R̂

Autocorrelation is blind to a chain stuck in the wrong place: a trace that never leaves one
metastable basin can look beautifully decorrelated. [`rhat`](@ref) — the Gelman–Rubin
potential scale reduction factor — catches this by comparing the spread *between*
independent chains to the spread *within* them. It tends to `1` as the chains mix to a
common distribution; above about `1.01` they have not yet agreed on one.

```@example diag
chains(n_therm, n; starts = (:random, :up, :random, :up)) =
    [begin
        s = IsingSystem([L, L]); init!(s, start, rng = Xoshiro(10 + i))
        m = MetropolisSampler(Xoshiro(10 + i), BoltzmannEnsemble(β = β))
        sweep!(s, m, n_therm)
        o = Measurements((E = energy,))
        for _ in 1:n; sweep!(s, m, 1); measure!(o, s); end
        data(o, :E)
     end for (i, start) in enumerate(starts)]

(; unthermalized = round(rhat(chains(0, 200)); digits = 3),
   thermalized   = round(rhat(chains(2_000, 2_000)); digits = 3))
```

Started cold and hot with no thermalization, the four chains disagree and R̂ reports it.
Given a warm-up and a longer run they converge on the same energy and R̂ falls to `1`. R̂
needs at least two chains, compares them over their shortest common length, and — being a
ratio of variances — says nothing about whether that common answer is the *right* one.

## Coverage: round trips and flatness

Generalized-ensemble runs have a sharper convergence criterion than either of the above: the
walker must traverse the whole sampled range, repeatedly.

[`Roundtrips`](@ref) counts completed traversals between two boundaries — a multicanonical
or Wang–Landau walker crossing from the low-energy to the high-energy end and back, or a
replica climbing the temperature schedule and returning. Round trips are the honest currency
of a flat-histogram run: a flat histogram built from a walker that reached each end once is
not converged.

```@setup rt
using Random, MonteCarloX
mutable struct Position
    x :: Float64
end
β = 2.0
U(x) = x^4 / 4 - β * x^2 / 2                 # two wells at ±√β, barrier β²/4
move!(sys, sampler) = let x′ = sys.x + 0.4 * randn(sampler.rng)
    accept!(sampler, U(sys.x) => U(x′)) && (sys.x = x′)
end
sys  = Position(-sqrt(β))
mcmc = MetropolisSampler(Xoshiro(1), FunctionLogWeight(:x, x -> -U(x)))
n_sweeps = 200_000
```

```@example rt
rt = Roundtrips(-sqrt(β), sqrt(β))        # the two wells
for _ in 1:n_sweeps
    move!(sys, mcmc)
    record!(rt, sys.x)
end
rt.count
```

[`flatness`](@ref), documented with the
[adaptive log-weights](../algorithms/targets.md#Adaptive-log-weights) it belongs to, measures
how even the visit histogram is over the bins the target allows. An unvisited bin counts as
unflat — infinitely so under `:mean_over_min` — because it is a bin the walker never reached.
Use the two together: flatness says the histogram is even, round trips say it was earned by
actually crossing the range.

For a [population](../algorithms/populations.md), [`exchange_statistics`](@ref) reports swap
acceptance **per adjacent schedule pair** rather than pooled over the schedule, because one stuck
pair is exactly the diagnostic that matters and pooling hides it. Under MPI each pair is counted
by the worker that owns it, so `pooled = true` is what gives the whole schedule — collective, and
it adds the counts before forming the rate, which is the only correct order.

## Tuning from a diagnostic

[`AdaptiveStep`](@ref) closes the loop on acceptance: during warm-up it nudges a random-walk
proposal's magnitude from each accept/reject decision (Robbins–Monro), driving the running
rate towards `target`.

```@setup adaptstep
using Random, MonteCarloX
logtarget(θ) = -sum(abs2, θ) / 2
rng = Xoshiro(1)
sampler = MetropolisSampler(rng, logtarget)
warmup, n = 200, 1_000
```

```@example adaptstep
function tune(sampler, rng, warmup, n)
    step = AdaptiveStep(0.1; target = 0.234)
    θ = [0.0, 0.0]
    for i in 1:(warmup + n)
        θ′  = θ .+ step_size(step) .* randn(rng, length(θ))
        acc = accept!(sampler, θ => θ′)
        acc && (θ = θ′)
        i <= warmup && adapt!(step, acc)      # warm-up only
    end
    return step
end

step_size(tune(sampler, rng, warmup, n))
```

**Stop calling `adapt!` when warm-up ends.** A proposal that keeps adapting depends on the
chain's history, and the chain is then no longer reversible; freezing the step restores
detailed balance for the sampling phase. The adaptor also assumes the target rate is
*reachable* by changing the magnitude — if something else caps acceptance (a stochastic
kernel in ABC-MCMC, say), the step drifts towards zero and `AdaptiveStep` warns rather than
silently freezing the chain.

[`optimize_exchange_interval!`](@ref) is the schedule analogue, setting each member's
post-exchange sweep count from the per-index autocorrelation times.

## What is not provided

Nothing decides that a run has converged, and no diagnostic is computed unless you call it —
`acceptance_rate` is the only one available without a recorded trace. Error estimators
([`blocking`](@ref), [`jackknife`](@ref), [`bootstrap`](@ref)) do ship, on the
[Error analysis](error_analysis.md) page, but they too only run when you call them.

## API reference

### Sampler counters

```@docs
steps
accepted
acceptance_rate
```

### Trace diagnostics

```@docs
ess(samples::AbstractVector{<:Real})
rhat
```

### Coverage

```@docs
Roundtrips
record!(rt::Roundtrips, x::Real)
reset!(rt::Roundtrips)
```

### Step-size adaptation

```@docs
AdaptiveStep
step_size
adapt!(a::AdaptiveStep, accepted::Bool)
reset!(a::AdaptiveStep)
```
