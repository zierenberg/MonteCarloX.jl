# MonteCarloX.jl

A modular Monte Carlo framework in Julia. MonteCarloX organizes Monte Carlo algorithms through
three model-agnostic concepts: **targets**, **samplers**, and **populations**.

Together, these specify an algorithm. You provide the system and its moves; executing the
algorithm on that system gives a simulation.

```julia
algorithm = MetropolisSampler(Xoshiro(42), BoltzmannEnsemble(β = 0.44))
for _ in 1:nsteps
    ΔE = model_specific_proposal(sys)          # model
    accept!(algorithm, ΔE) && model_specific_modification!(sys)
end
```

`model_specific_proposal` and `model_specific_modification!` are placeholders. MonteCarloX does
not prescribe their names or signatures. The model supplies proposal information and applies an
accepted change; the sampler only makes the decision.

## The three concepts

| Concept | Role |
|---|---|
| **Target** | specifies what is sampled: a log-weight, conditional, proposal–target pair, or rates |
| **Sampler** | performs the stochastic draw or decision: independent, accept/reject, select, or kinetic |
| **Population** | optionally coordinates several targets and samplers |

These are the building blocks of the algorithm. For example, a Boltzmann target plus a Metropolis
accept sampler specifies canonical Metropolis sampling. A population of target–sampler pairs plus
an exchange policy specifies parallel tempering. A population of Boltzmann targets and Metropolis
samplers plus an annealing and resampling schedule specifies population annealing.

The system and the moves are outside this composition: they represent the model being studied.
Putting an algorithm together with a system and executing its algorithm-specific flow produces a
simulation. Core sampler interfaces consume values and return decisions; they do not impose a
universal system type, proposal function, or commit function. Specialized adapters described
later may use optional hooks. See [Algorithms and simulations](algorithms/index.md) for details.

### Target — *what to sample*

A log-weight scores a configuration: `logweight(lw, x)`. The target is
``\pi(x) \propto \exp(\mathrm{logweight}(x))`` — Boltzmann ``-\beta E`` in statistical physics,
a log-posterior in inference. Together with the observable values reported by a move, it is the
statistical information an accept sampler needs.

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

### Sampler — *how to draw or decide*

The sampler makes the draw or the decision. Samplers separate independent proposal sampling
from Markov-chain decisions:

- **Independent** ([`IndependentSampler`](@ref)) — draw with no memory, then reweight or reject:
  [`ImportanceSampling`](@ref), [`RejectionSampling`](@ref).
- **Accept** ([`AbstractAcceptSampler`](@ref)) — propose, then accept or reject a chain move:
  [`MetropolisSampler`](@ref), [`GlauberSampler`](@ref),
  [`AcceptSampler`](@ref).
- **Select** ([`AbstractSelectSampler`](@ref)) — choose among outcomes, never rejecting:
  [`GibbsSampler`](@ref), [`KineticSampler`](@ref).

[`accept!`](@ref) takes what your move can cheaply report:

```@setup accept
using Random, MonteCarloX
sampler   = MetropolisSampler(Xoshiro(1), BoltzmannEnsemble(β = 0.5))
composite = MetropolisSampler(Xoshiro(2),
                BoltzmannEnsemble(:E; β = 0.5) + MulticanonicalEnsemble(:M2, 0:1.0:4))
ΔE, E_old, E_new, m, m_new, logq = -0.3, 1.0, 0.7, 1.5, 2.5, 0.1
```

```@example accept
accept!(sampler, ΔE)                          # a difference — needs a linear log-weight
accept!(sampler, E_old => E_new)              # endpoints — works for any log-weight
accept!(composite, (E = ΔE, M2 = m => m_new)) # one field per observable
accept!(sampler, ΔE; correction = logq)       # asymmetric proposal
nothing # hide
```

The pair reads in flow order: where the chain *is* ``\Rightarrow`` where it would *go*.

### Population — *coordination among algorithms*

A [`Population`](@ref) coordinates several targets and their samplers over a backend
([`ThreadsBackend`](@ref), [`MPIBackend`](@ref)). One script serves both:
[`distribute`](@ref) says which members this worker owns, and
[`with_parallel`](@ref) runs the per-member work.

```@setup pop
using Random, MonteCarloX
mutable struct Position
    x :: Float64
end
U(x, β) = x^4 / 4 - β * x^2 / 2          # pitchfork at β = 0: one well below, two at ±√β above
energy(p::Position) = U(p.x, 2.0)
sweep!(sys, sampler, n) = for _ in 1:n
    x′ = sys.x + 0.3 * randn(sampler.rng)
    accept!(sampler, energy(sys) => U(x′, 2.0)) && (sys.x = x′)
end
pop = Population(init(:threads), 4) do i
    (MetropolisSampler(Xoshiro(i), BoltzmannEnsemble(β = 0.5i)), Position(1.0))
end
```

```@example pop
with_parallel(pop) do i, sys, sampler
    sweep!(sys, sampler, 1)
end
exchange!(pop, energy)                    # neighbours trade log-weights
```

The members each retain their own target, sampler, and system. Combining is explicit, so nothing
communicates behind your back:
[`reduce_to_root!`](@ref), [`broadcast_from_root!`](@ref), [`gather_to_root`](@ref), and
`with_parallel(f, pop; combine = &)` for a population-wide answer. Population algorithms differ
in how they coordinate the members. For example, parallel tempering exchanges targets, while
population annealing resamples configurations along a target schedule.

## Named methods as algorithms

MonteCarloX keeps familiar method names without requiring one framework type per name.
Multicanonical combines an adaptive target with an accept sampler. Parallel tempering combines
several target–sampler pairs with population exchange. Population annealing coordinates target
and Metropolis-sampler pairs with an annealing schedule and resampling.

- **Markov chain Monte Carlo** — [accept and select](algorithms/samplers.md#Markov-chain-Monte-Carlo)
  with fixed or adaptive [log-weights](algorithms/targets.md#Log-weights).
- **Kinetic Monte Carlo** — [continuous-time selection](algorithms/samplers.md#Kinetic-Monte-Carlo)
  from a rate-based target.
- **Direct sampling** — [importance and rejection sampling](algorithms/samplers.md#Independent-Monte-Carlo).
- **Populations** — [coordinate multiple targets and samplers](algorithms/populations.md),
  including parallel tempering.

See the [algorithm catalogue](algorithms/catalogue.md) for named methods and examples.

Continuous-state stochastic dynamics (Langevin / Fokker–Planck) are out of scope; use
[StochasticDiffEq.jl](https://github.com/SciML/StochasticDiffEq.jl).

## Systems

The algorithm components are model-agnostic; model families live in companion packages.
`MCXSpins` provides states, updates and observables for Ising and Blume–Capel models. Other model
packages can use their own move and update APIs; they only need to translate their information
at the sampler call. To bring your own, see
[Bring Your Own Model](getting_started/build_your_own_system.md).

## Infrastructure

Everything around the sampling decision, and all of it optional — a `push!` into your own
vector measures just as well, and no sampler reaches for any of it.

- [Measurements](infrastructure/measurements.md) — [`Measurements`](@ref) pairs observables
  with containers and records them on a step, time, or every-call schedule.
- [Diagnostics](infrastructure/diagnostics.md) — [`acceptance_rate`](@ref),
  [`autocorrelation_time`](@ref) and honest error bars, [`ess`](@ref), [`rhat`](@ref), plus
  [`flatness`](@ref) and [`Roundtrips`](@ref) for flat-histogram coverage.
- [Reweighting](infrastructure/reweighting.md) — [`reweight`](@ref) one sample set into a
  family of ensembles, [`wham`](@ref) to combine many histograms.
- [Checkpointing](infrastructure/checkpointing.md) — [`CheckpointSession`](@ref) for
  restartable runs, including per-rank files under MPI.
- [Binned data](infrastructure/binned.md) — [`BinnedObject`](@ref), the discrete or
  continuous binning shared by tables, histograms, and densities.

Any `AbstractRNG` works and is passed explicitly, so switching is a one-line change: `Xoshiro`
as a modern default, `MersenneTwister` for compatibility. The RNG lives in the sampler, so a
checkpoint resumes its stream. [`MutableRandomNumbers`](@ref) — an RNG whose individual draws
can be overwritten and replayed, aimed at rare-event sampling of stochastic dynamics — is
experimental and not yet used by any sampler.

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
