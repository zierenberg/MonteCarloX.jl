# MonteCarloX.jl

A modular Monte Carlo framework in Julia. **You own the system and the move; MonteCarloX owns the
decision.** Replace the system and the algorithmic loop is unchanged, so every simulation is a
template.

```julia
sampler = MetropolisSampler(Xoshiro(42), BoltzmannEnsemble(β = 0.44))
for _ in 1:nsteps
    ΔE = propose_a_change(sys)          # yours
    accept!(sampler, ΔE) && commit!(sys)    # ours
end
```

## Four layers

Everything in the package sits in one of four layers, each built on the one above.

### 1. Log-weight — *what* to sample

A log-weight scores a configuration: `logweight(lw, x)`. The target is
``\pi(x) \propto \exp(\mathrm{logweight}(x))`` — Boltzmann ``-\beta E`` in statistical physics,
a log-posterior in inference. It is the only thing a sampler needs to know about your problem.

| | |
|---|---|
| [`LinearLogWeight`](@ref) | ``a\,x`` — the one form where a *difference* determines the change |
| [`BinnedLogWeight`](@ref) | a table over bins |
| [`BoxLogWeight`](@ref) | `0` inside an interval, `-Inf` outside |
| [`FunctionLogWeight`](@ref) | any callable |

Physics presets build these: [`BoltzmannEnsemble`](@ref), [`MicrocanonicalEnsemble`](@ref),
[`GrandCanonicalEnsemble`](@ref). Adding them composes:
`BoltzmannEnsemble(:E, β = 1.0) + BinnedLogWeight(:M, bins)`.

Some log-weights **adapt**: they record what they sample and rewrite themselves, which is what
turns a sampler into a flat-histogram method — [`MulticanonicalEnsemble`](@ref),
[`WangLandauEnsemble`](@ref), [`SAMCEnsemble`](@ref). They keep a histogram of what they
sampled — `Histogram(sampler)`, a `StatsBase.Histogram` you can plot directly — and refine on
[`adapt!`](@ref).

### 2. Sampler — *how* to move

A sampler makes the draw or the decision. Samplers separate independent proposal sampling
from Markov-chain decisions:

- **Independent** ([`IndependentSampler`](@ref)) — draw with no memory, then reweight or reject:
  [`ImportanceSampling`](@ref), [`RejectionSampling`](@ref).
- **Accept** ([`AbstractAcceptSampler`](@ref)) — propose, then accept or reject a chain move:
  [`MetropolisSampler`](@ref), [`GlauberSampler`](@ref),
  [`MetropolisHastingsSampler`](@ref).
- **Select** ([`AbstractSelectSampler`](@ref)) — choose among outcomes, never rejecting:
  [`HeatBathSampler`](@ref), [`Gillespie`](@ref).

[`accept!`](@ref) takes what your move can cheaply report:

```julia
accept!(sampler, ΔE)                          # a difference — needs a linear log-weight
accept!(sampler, E_old => E_new)              # endpoints — works for any log-weight
accept!(sampler, (E = ΔE, M2 = m => m_new))   # one field per observable
accept!(sampler, ΔE; correction = logq)       # asymmetric proposal
```

The pair reads in flow order: where the chain *is* ``\Rightarrow`` where it would *go*.

### 3. Population — *many at once*

A [`Population`](@ref) drives several chains together over a backend
([`ThreadsBackend`](@ref), [`MPIBackend`](@ref)). One script serves both:
[`distribute`](@ref) says which members this worker owns, and
[`with_parallel`](@ref) runs the per-member work.

```julia
with_parallel(pop) do i, sys, sampler
    sweep!(sys, sampler, 1)
end
exchange!(pop, energy)                    # neighbours trade log-weights
```

Combining is explicit, so nothing communicates behind your back:
[`reduce_to_root!`](@ref), [`broadcast_from_root!`](@ref), [`gather_to_root`](@ref), and
`with_parallel(f, pop; combine = &)` for a population-wide answer. Parallel tempering,
parallel multicanonical and replica-exchange Wang–Landau are all this layer plus a choice of
log-weight — there is no separate type for each.

### 4. Measurement and analysis

[`Measurements`](@ref) isadaptive named observables on a schedule; [`labels`](@ref) tags each tick
with its source so [`group_samples`](@ref) can regroup afterwards.
[`reweight`](@ref) moves samples between log-weights, and [`wham`](@ref) solves for one
log-density from several biased runs — including windowed ones.

## Method classes

A named method is a sampler plus a target, sometimes a population, and your moves — not a type
of its own. Multicanonical sampling is the accept sampler with an adaptive log-weight; parallel
tempering is the same sampler in a population that exchanges log-weights.

- **Markov chain Monte Carlo** — [accept and select](algorithms/markov_chain_monte_carlo.md)
  with fixed or adaptive [log-weights](algorithms/logweight.md).
- **Kinetic Monte Carlo** — [continuous-time dynamics](algorithms/kinetic_monte_carlo.md) from a
  rate-based event source; `advance!` runs the event loop.
- **Direct sampling** — [simple, importance, and rejection sampling](algorithms/direct_sampling.md).
- **Populations** — [coordinate multiple samplers](algorithms/population_monte_carlo.md),
  including parallel tempering.

See the [algorithm catalogue](algorithms/catalogue.md) for named methods and examples.

Continuous-state stochastic dynamics (Langevin / Fokker–Planck) are out of scope; use
[StochasticDiffEq.jl](https://github.com/SciML/StochasticDiffEq.jl).

## Systems

The core is model-agnostic; model families live in companion packages. `MCXSpins` provides
states, updates and observables for Ising and Blume–Capel models, so a simulation reduces to
choosing a sampler and running the loop. To bring your own, see
[Build Your Own System](getting_started/build_your_own_system.md).

## Infrastructure

[`BinnedObject`](@ref) (discrete or continuous binning, shared by tables and histograms) ·
[`CheckpointSession`](@ref) for restartable runs · [`flatness`](@ref) and round-trip monitoring ·
[`MutableRandomNumbers`](@ref), an RNG whose draws you can perturb, for rare-event sampling of
stochastic dynamics.

Any `AbstractRNG` works and is passed explicitly, so switching is a one-line change: `Xoshiro`
as a modern default, `MersenneTwister` for compatibility.

## Examples as templates

Each example is self-contained, and its structure survives replacing the system:

- **Statistical mechanics** — importance sampling, multicanonical, parallel tempering,
  Wang–Landau for Ising and Blume–Capel.
- **Bayesian inference** — coin flips, linear regression, hierarchical models.
- **Stochastic processes** — Poisson, birth–death, dimerization via Gillespie.
- **Large deviations** — rare fluctuations in sums of random variables and the
  Ornstein–Uhlenbeck process.
- **Infrastructure** — checkpointing, threads and MPI.

## Related packages

Lattice and many-body: [MonteCarlo.jl](https://github.com/carstenbauer/MonteCarlo.jl),
[Carlo.jl](https://github.com/lukas-weber/Carlo.jl),
[SpinMC.jl](https://github.com/fbuessen/SpinMC.jl),
[Sunny.jl](https://github.com/SunnySuite/Sunny.jl).
Bayesian inference: [Turing.jl](https://github.com/TuringLang/Turing.jl),
[AbstractMCMC.jl](https://github.com/TuringLang/AbstractMCMC.jl),
[AdvancedHMC.jl](https://github.com/TuringLang/AdvancedHMC.jl),
[BAT.jl](https://github.com/bat/BAT.jl).
Integration: [Cuba.jl](https://github.com/giordano/Cuba.jl),
[QuasiMonteCarlo.jl](https://github.com/SciML/QuasiMonteCarlo.jl).

MonteCarloX stays focused on compact, model-agnostic building blocks; these offer specialized
ecosystems for their domains. See [benchmarks](generated/benchmark_overview.md) for measured
comparisons.
