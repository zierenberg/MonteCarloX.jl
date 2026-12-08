# MonteCarloX.jl

A modular Monte Carlo framework in Julia. **You own the system and the move; MonteCarloX owns the
decision.** Replace the system and the algorithmic loop is unchanged, so every simulation is a
template.

```julia
alg = MetropolisAlgorithm(Xoshiro(42), BoltzmannEnsemble(β = 0.44))
for _ in 1:nsteps
    ΔE = propose_a_change(sys)          # yours
    accept!(alg, ΔE) && commit!(sys)    # ours
end
```

## Four layers

Everything in the package sits in one of four layers, each built on the one above.

### 1. Log-weight — *what* to sample

A log-weight scores a configuration: `logweight(lw, x)`. The target is
``\pi(x) \propto \exp(\mathrm{logweight}(x))`` — Boltzmann ``-\beta E`` in statistical physics,
a log-posterior in inference. It is the only thing an algorithm needs to know about your problem.

| | |
|---|---|
| [`LinearLogWeight`](@ref) | ``a\,x`` — the one form where a *difference* determines the change |
| [`BinnedLogWeight`](@ref) | a table over bins |
| [`BoxLogWeight`](@ref) | `0` inside an interval, `-Inf` outside |
| [`FunctionLogWeight`](@ref) | any callable |

Physics presets build these: [`BoltzmannEnsemble`](@ref), [`MicrocanonicalEnsemble`](@ref),
[`GrandCanonicalEnsemble`](@ref). Adding them composes:
`BoltzmannEnsemble(:E, β = 1.0) + BinnedLogWeight(:M, bins)`.

Some log-weights **adapt**: they record what they visit and rewrite themselves, which is what
turns a sampler into a flat-histogram method — [`MulticanonicalEnsemble`](@ref),
[`WangLandauEnsemble`](@ref), [`SAMCEnsemble`](@ref). They keep a
[`MonteCarloX.histogram`](@ref) and refine on [`update_logweight!`](@ref).

### 2. Algorithm — *how* to move

Algorithms separate independent proposal sampling from Markov-chain decisions:

- **Sample** ([`AbstractSampling`](@ref)) — independently draw and reweight or reject:
  [`ImportanceSampling`](@ref), [`RejectionSampling`](@ref).
- **Accept** ([`AbstractAcceptAlgorithm`](@ref)) — propose, then accept or reject a chain move:
  [`MetropolisAlgorithm`](@ref), [`GlauberAlgorithm`](@ref),
  [`MetropolisHastingsAlgorithm`](@ref).
- **Select** ([`AbstractSelectAlgorithm`](@ref)) — choose among outcomes, never rejecting:
  [`HeatBathAlgorithm`](@ref), [`Gillespie`](@ref).

[`accept!`](@ref) takes what your move can cheaply report:

```julia
accept!(alg, ΔE)                          # a difference — needs a linear log-weight
accept!(alg, E_old => E_new)              # endpoints — works for any log-weight
accept!(alg, (E = ΔE, M2 = m => m_new))   # one field per observable
accept!(alg, ΔE; correction = logq)       # asymmetric proposal
```

The pair reads in flow order: where the chain *is* ``\Rightarrow`` where it would *go*.

### 3. Population — *many at once*

A [`Population`](@ref) drives several chains together over a backend
([`ThreadsBackend`](@ref), [`MPIBackend`](@ref)). One script serves both:
[`distribute`](@ref) says which members this worker owns, and
[`with_parallel`](@ref) runs the per-member work.

```julia
with_parallel(pop) do i, sys, alg
    sweep!(sys, alg, 1)
end
exchange!(pop, energy)                    # neighbours trade log-weights
```

Combining is explicit, so nothing communicates behind your back:
[`reduce_to_root!`](@ref), [`broadcast_from_root!`](@ref), [`gather_to_root`](@ref), and
`with_parallel(f, pop; combine = &)` for a population-wide answer. Parallel tempering,
parallel multicanonical and replica-exchange Wang–Landau are all this layer plus a choice of
log-weight — there is no separate type for each.

### 4. Measurement and analysis

[`Measurements`](@ref) records named observables on a schedule; [`labels`](@ref) tags each tick
with its source so [`group_samples`](@ref) can regroup afterwards.
[`reweight`](@ref) moves samples between log-weights, and [`wham`](@ref) solves for one
log-density from several biased runs — including windowed ones.

## Method classes

- **Markov chain Monte Carlo** — [overview](algorithms/markov_chain_monte_carlo.md),
  [Metropolis](algorithms/metropolis.md), [multicanonical](algorithms/multicanonical.md).
- **Kinetic Monte Carlo** — [continuous-time dynamics](algorithms/kinetic_monte_carlo.md) from a
  rate-based event source; `advance!` runs the event loop.
- **Basic sampling** — [i.i.d. and importance sampling](algorithms/basic_sampling.md) as
  one-line idioms over log-weights.
- **Population Monte Carlo** — [planned](algorithms/population_monte_carlo.md): annealed IS,
  SMC samplers, population annealing, nested sampling.

The classes combine: population MC uses MCMC as its per-particle kernel, and MCMC on the random
numbers behind a KMC trajectory gives rare-event sampling of stochastic dynamics.

Continuous-state stochastic dynamics (Langevin / Fokker–Planck) are out of scope; use
[StochasticDiffEq.jl](https://github.com/SciML/StochasticDiffEq.jl).

## Systems

The core is model-agnostic; model families live in companion packages. `MCXSpins` provides
states, updates and observables for Ising and Blume–Capel models, so a simulation reduces to
choosing an algorithm and running the loop. To bring your own, see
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
