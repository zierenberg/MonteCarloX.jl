# Kinetic Monte Carlo

Kinetic Monte Carlo (KMC) simulates continuous-time Markov processes on a discrete state space by sampling **when** the next event happens and **which** event happens.
The chain advances in real (or simulation) time according to event rates rather than in discrete attempt-and-accept steps.

This page sets up the vocabulary and API shared by every KMC algorithm in MonteCarloX.
Concrete algorithms — [Gillespie](#gillespie-workflow) and the [n-fold way](#n-fold-way-rejection-free) — are documented as sections below until they grow into their own subpages.

## How this differs from MCMC

- [MCMC](markov_chain_monte_carlo.md) targets a stationary distribution via discrete propose-and-accept steps; time is fictitious.
- KMC simulates a continuous-time Markov chain whose marginals follow the master equation; time is physical.

Conceptually, KMC trajectories can be viewed as samples from a distribution on path space ``\pi(\omega) = p(\omega \mid \lambda)`` with ``\omega = (x_t)_{t \in [0,T]}``. The KMC interface is a computational specialization for this path-space sampling when the dynamics is a CTMC with known rates.

## Gillespie workflow
At each step:
1. compute total rate
2. sample waiting time ``\mathrm{d}t \sim \mathrm{Exp}(\lambda_\mathrm{tot})``
3. sample event index proportional to rates
4. advance time and apply event update

`Gillespie` stores `steps` and current `time`.

## Minimal loop
```julia
using Random
using MonteCarloX

alg = Gillespie(MersenneTwister(10))
rates = [0.5, 1.0]  # e.g. birth, death
for _ in 1:10000
    t, event = step!(alg, rates)
    # apply event to your state
    # update rates from new state
end
```

## `step!` vs `advance!`
- `step!`: one event at a time (full manual control)
- `advance!`: run until `total_time`, with optional callbacks (`observe!`, `modify!`)

Example with explicit state + event source:
```julia
using Random
using MonteCarloX

sys = Dict(:N => 30)
event_source(sys::Dict{Symbol,Int}) = [0.2 * sys[:N], 0.1 * sys[:N]]
alg = Gillespie(MersenneTwister(11))

modify_cb = (state, event, t) -> begin
    if event == 1
        state[:N] += 1
    elseif event == 2
        state[:N] = max(0, state[:N] - 1)
    end
end

advance!(alg, sys, 20.0; modify!=modify_cb)
```

## Event sources supported
- raw vectors of rates
- `StatsBase` weights
- rate-based event handlers (`AbstractEventHandlerRate`)
- time-ordered event queues (`AbstractEventHandlerTime`)
- callback `rates_at_time(t)`

These are *passive* sources: your `modify!` keeps them current. In addition, MonteCarloX
ships event **generators** — sources that maintain their own rate ledger from a small model
interface, the same growing-family pattern as the ensembles:

- [`SiteEvents`](@ref)`(sys, rates)` — sites change their local states (spin systems,
  contact processes, ecological lattice models). Events are `(i, s_new)`; an event
  invalidates only the rates of the site and its `partners`. Model interface: `nsites`,
  `local_alternatives`, `partners`, `modify!`.
- [`ReactionEvents`](@ref)`(sys, rates)` — reaction channels of a well-mixed network.
  Events are channel indices; all propensities are re-evaluated after each event. Model
  interface: `nreactions`, `modify!`.

The rate rule is any callable — intrinsic physics written out, or an induced rule such as
[`NFoldRates`](@ref):

```julia
src = ReactionEvents(sys, (s, r) -> r == 1 ? s.k_on * s.A * s.B : s.k_off * s.AB)
advance!(Gillespie(rng), src, T; observe!)
```

## n-fold way (rejection-free)

The literature introduces the n-fold way (Bortz–Kalos–Lebowitz, 1975) as an *algorithm*:
instead of proposing spin flips and rejecting most of them at low temperature, jump directly
from event to event with Poissonian waiting times. In MonteCarloX it factors accordingly —
**the n-fold way IS a Gillespie algorithm**: Gillespie's clock over balance-induced
site-transition rates. [`NFoldRates`](@ref) is that rate rule,

```math
\text{rate} = \texttt{transition\_rate}(\text{balance},\ \texttt{logweight}(\text{ensemble}, \Delta E)),
```

the same balance function the Metropolis/Glauber accept step uses in discrete time, read as
a continuous-time rate. Sampling is the ordinary KMC loop over a `SiteEvents` source:

```julia
sys = IsingSystem([L, L]; J=1)
src = SiteEvents(sys, NFoldRates(β=β))       # rejection-free Metropolis dynamics
advance!(Gillespie(rng), src, total_time;
         observe! = (s, event, t) -> ...)    # sees the state BEFORE each jump;
                                             # weight observables by the elapsed time
```

Time averages equal the ensemble averages of the embedded Metropolis/Glauber chain. Any
system implementing the site interface works — the same generator drives an ecological
model with intrinsic rates instead of `NFoldRates`.

## Low-level building blocks
- `next_time`: waiting-time sampling (homogeneous or thinning-based)
- `next_event`: event-index sampling
- `next`: one combined draw ``(\mathrm{d}t,\, \text{event})``

## Example map (algorithm ↔ application)
- **Birth-death dynamics** (`Gillespie`): `examples/stochastic_processes/gillespie_birth_death.ipynb`
- **Reaction-network dynamics** (`Gillespie` + `ReactionEvents`): `examples/stochastic_processes/gillespie_dimerization.ipynb`
- **Poisson primitives / low-level event draws**: `examples/stochastic_processes/kmc_poisson.ipynb`

## API reference
```@docs
AbstractKineticMonteCarlo
Gillespie
SiteEvents
NFoldRates
ReactionEvents
EventRateTree
next
step!
next_time
next_event
advance!
reset!(alg::AbstractKineticMonteCarlo)
```