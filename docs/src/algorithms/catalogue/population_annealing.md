# Population annealing

Population annealing runs many replicas down one schedule together, resampling the population at
each step so that replicas in relevant regions are duplicated and stranded ones are discarded. It
is the population counterpart to [replica exchange](replica_exchange.md), and the two differ in
how they use a schedule:

| | Replica exchange | Population annealing |
|---|---|---|
| Members sit | **across** the schedule at once | **at one** schedule value, all together |
| The schedule is indexed by | position, via [`indices`](@ref) | step, by the caller's loop |
| Members interact by | swapping with a neighbour | being copied or dropped |
| Gives you | per-temperature samples | per-temperature samples **and** the free energy |

That last row is the reason to anneal. Exchange cannot give you ``Z``: it moves replicas between
fixed weights and never has to normalize anything. [`resample!`](@ref) must normalize, so the free
energy falls out of the step it was going to take anyway.

## The loop

Each step of the schedule does three things:

1. **Reweight** — member `i` gets `logτᵢ = -(β[k+1] - β[k]) * Eᵢ`, how much more likely its
   current state becomes at the next temperature.
2. **Resample** — [`resample!`](@ref) replaces the population by draws proportional to `exp.(logτ)`
   and returns `ΔlogZ = logsumexp(logτ) - log(R)`.
3. **Equilibrate** — each replica sweeps at the new temperature.

Only the systems move. The samplers stay with their members, so two copies of one replica keep
**different RNG streams** and diverge from the next sweep onwards — which is what makes them
independent samples again rather than one trajectory counted twice.

## A free energy that can be checked

Take ``E(x) = x^2/2`` on the box ``[-L, L]``. The partition function is known in closed form,
``Z(\beta) = \sqrt{2\pi/\beta}\,\mathrm{erf}(L\sqrt{\beta/2})``, with ``Z(0) = 2L`` the box
itself — so the accumulated increments can be checked against the exact answer instead of against
themselves:

```@example pa
using Random, StatsBase, MonteCarloX

const L = 5.0

mutable struct Position
    x :: Float64
end
energy(w) = w.x^2 / 2

function anneal(R, βs, nsweeps)
    pop = Population(init(:threads), R) do i
        rng = Xoshiro(1000 + i)
        (MetropolisSampler(rng, BoltzmannEnsemble(β = first(βs))), Position(L * (2rand(rng) - 1)))
    end

    logZ = log(2L)                                        # Z(0) is the box
    for k in 1:(length(βs) - 1)
        Δβ = βs[k + 1] - βs[k]
        logZ += resample!(pop, [-Δβ * energy(sys) for sys in systems(pop)])
        with_parallel(pop) do _, sys, sampler
            sampler.logweight = BoltzmannEnsemble(β = βs[k + 1])
            for _ in 1:nsweeps
                x′ = sys.x + 0.5 * randn(sampler.rng)
                abs(x′) <= L || continue                  # the box, as a symmetric proposal
                accept!(sampler, energy(sys) => x′^2 / 2) && (sys.x = x′)
            end
        end
    end
    return logZ, pop
end

logZ, pop = anneal(1_000, range(0.0, 1.0; length = 60), 30)
logZ
```

At ``\beta = 1`` and ``L = 5`` the error function is `1` to seven digits, so the exact value is
just ``\log\sqrt{2\pi}``:

```@example pa
exact = log(sqrt(2π))
(estimate = logZ, exact = exact, error = logZ - exact)
```

The final population is the ``\beta = 1`` Gaussian, which is the independent check that the
annealing tracked equilibrium rather than merely accumulating arithmetic:

```@example pa
xs = [sys.x for sys in systems(pop)]
(mean = mean(xs), var = var(xs))      # the target has mean 0, variance 1
```

## What controls the error

The free-energy estimate is consistent, not exact at finite size, and two knobs control it
independently:

- **Population size `R`.** Each `ΔlogZ` is a log of a sample mean, so its error falls as
  ``1/\sqrt{R}`` and the bias as ``1/R``.
- **Schedule resolution.** Too large a `Δβ` and the weights `exp.(logτ)` span orders of
  magnitude, so a handful of replicas take the whole population and the effective sample size
  collapses. [`ess`](@ref) on the weights is the diagnostic; a schedule fine enough keeps it a
  decent fraction of `R`.

Neither is a convergence criterion. Run two population sizes and compare, as with any Monte Carlo
estimate.

## Under MPI

The same script runs unchanged — `resample!` is collective and every rank must call it. Note that
the present implementation gathers the systems on the root and broadcasts the resampled set, so
each rank holds `size(pop)` systems for the duration of the call. That is the simple
implementation, not the scalable one; it is fine while a system is small next to the population.

## See also

- [Replica exchange](replica_exchange.md) — the same schedule, traversed rather than walked.
- [Annealed importance sampling](annealed_importance.md) — one walker down a schedule, reweighted
  rather than resampled.
