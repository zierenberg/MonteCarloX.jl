# Samplers

The sampler is the stochastic mechanism of an algorithm. The method families are independent
sampling, Markov-chain Monte Carlo, and kinetic Monte Carlo:

| Family | Operation |
|---|---|
| independent sampling | retain or weight independent proposal draws |
| Markov-chain Monte Carlo | accept a transition or select from a conditional |
| kinetic Monte Carlo | select an event together with its waiting time |

At the interface level the Markov-chain family splits by the primitive of its update: accept a
proposal, select a candidate, or step to the next event. Continuous time is the third of these,
not a special case of the second — an event queue pops the earliest event and selects nothing. A
model remains responsible for generating proposals or candidates, applying changes, and recording
observations.

![Sampler workflows](../assets/sampler_workflows.svg)

Blue boxes are sampler calls; gray boxes and loop control belong to the simulation.

## Independent Monte Carlo

Independent sampling draws
```math
X_1,\ldots,X_n \overset{\mathrm{iid}}{\sim} q
```
from a proposal ``q``. If ``q \ne p``, the importance identity
```math
\mathbb{E}_p[f(X)]
= \frac{\mathbb{E}_q[f(X)\,p(X)/q(X)]}{\mathbb{E}_q[p(X)/q(X)]}
```
recovers expectations under the target. Rejection sampling instead obtains unweighted target
draws by keeping ``x`` with probability ``p(x)/(M q(x))`` for a global envelope bound.

```@setup indep
using Random, Distributions, MonteCarloX
rng, proposal, target, n_attempts = Xoshiro(1), Normal(0, 2), Normal(), 100
```

```@example indep
samples, weights = sample!(ImportanceSampling(rng, proposal => target), n_attempts)
nothing # hide
```

### Variants

| Form | Meaning |
|---|---|
| `ImportanceSampling(rng, proposal => target)` | retain every proposal with an importance weight |
| `RejectionSampling(rng, proposal => target; logM)` | retain proposals accepted against an envelope |
| `IndependentSampler(rng, proposal => target)` | general importance-mode constructor |
| `IndependentSampler(rng, proposal => target; logM)` | general rejection-mode constructor |

| Call | Result |
|---|---|
| `sample!(ImportanceSampling(...), n)` | `(samples, importance_weights)` for `n` proposal attempts |
| `sample!(RejectionSampling(...), n)` | accepted target samples from at most `n` proposal attempts |

The source must support drawing and log-density evaluation. A bare callable target is interpreted
as a log-weight.

When target draws are unavailable, independent importance sampling evaluates each proposal
under both source and target and stores
``g_i = \log p(x_i) - \log q(x_i)``. Use `ess(iw)` to assess weight concentration and
`log_normalization(iw)` to estimate ``\log Z_p/Z_q``.

Rejection sampling keeps proposal `x` with probability ``p(x)/(M q(x))``. The finite `logM`
bound must hold globally; sampled-point checks can detect violations but cannot prove the
bound. The resulting acceptance rate estimates the usable normalization ratio.

## Markov-chain Monte Carlo

MCMC constructs a dependent sequence ``X_{t+1} \sim K(X_t,\cdot)`` whose stationary distribution
is the target ``p``. Ergodicity then gives
```math
\frac{1}{n}\sum_{t=1}^n f(X_t) \longrightarrow \mathbb{E}_p[f(X)].
```
MonteCarloX supports two transition constructions: accept a proposed move, or directly select a
new state from a conditional. They are sibling paths, not hierarchy levels.

### Acceptance-based MCMC

An accept sampler turns a proposal ``q(x' \mid x)`` into a transition by accepting with
probability ``a(x,x')``. The proposal and target enter through the log-ratio
```math
\log R =
\log p(x')-\log p(x)
+\log q(x\mid x')-\log q(x'\mid x).
```
A balance function such as Metropolis or Glauber maps this ratio to an acceptance probability.
The model provides only the target and proposal information it can calculate cheaply:

```julia
change = model_specific_proposal(sys)
accept!(sampler, change) && model_specific_apply!(sys, change)
```

Names prefixed `model_specific_` are placeholders: the model supplies them, and MonteCarloX
prescribes neither their names nor their signatures.

#### Variants

| Form | Meaning |
|---|---|
| `MetropolisSampler(rng, target)` | accept sampler with Metropolis balance |
| `GlauberSampler(rng, target)` | accept sampler with Glauber balance |
| `AcceptSampler(rng, target, balance)` | accept sampler with an explicit balance |

The target may be fixed or adaptive. The balance changes the acceptance kernel, while the target
changes what the algorithm samples.

| Call | Meaning |
|---|---|
| `accept!(sampler, Δ)` | one observable change; the target must be linear |
| `accept!(sampler, old => new)` | old and proposed observable values; any target |
| `accept!(sampler, changes::NamedTuple)` | changes for several named observables |
| `accept!(sampler, value; correction = logq)` | add a proposal-ratio or other additive correction |
| `accept_logratio!(sampler, logR)` | provide the complete log acceptance ratio |

The return value is `true` or `false`. Endpoints are written in flow order, `old => new`. A named
tuple may mix linear changes and endpoints, for example `(E = ΔE, M = M_old => M_new)`. See
the [Metropolis catalogue entries](catalogue/metropolis.md) for complete recipes.

For a full chain, proposing and applying remain model-owned:

```julia
function metropolis_chain(rng, target, n)
    sampler = MetropolisSampler(rng, target)
    x, chain = 0.0, Float64[]
    for _ in 1:n
        proposed = model_specific_proposal(rng, x)
        accept!(sampler, x => proposed) && (x = proposed)
        push!(chain, x)
    end
    return chain
end
```

For asymmetric proposals, pass
`correction = log(q(old | new) / q(new | old))`. A balance function turns the complete log-ratio
into an acceptance probability; it cannot compensate for an invalid proposal or correction.

### Selection-based MCMC

Select samplers draw directly from a conditional or a finite candidate set. For Gibbs sampling,
```math
X_i^{(t+1)} \sim p(x_i \mid X_{-i}^{(t)}).
```
Repeated coordinate selection leaves the joint target invariant when the supplied conditionals
are correct. There is no accept/reject decision; a sampled value equal to the current one is
simply a valid self-transition.

```julia
i = model_specific_coordinate(sys)
value = select!(sampler, sys, i)
model_specific_apply!(sys, i, value)
```

#### Variants

| Form | Meaning |
|---|---|
| `GibbsSampler(rng, conditional)` | select directly from a model-provided conditional |
| `heat_bath_logweights(target, changes)` | heat-bath log-weights from a linear target and the changes |

`GibbsSampler` is the one value-selection engine, and the conditional is the system's: it
enumerates its candidates, says what each would change, and maps the returned index back.
`heat_bath_logweights` turns those changes into conditional log-weights. For kinetic selection,
`KineticSampler(rng)` receives rates from an event source at each step rather than storing a
target.

| Call | Meaning |
|---|---|
| `select!(GibbsSampler(...), state, i)` | draw from a model-provided conditional |
| `select!(GibbsSampler(...), logweights)` | draw an index from candidate log-weights |

A conditional returns either a sampleable distribution — then `select!` returns the value drawn
— or the log-weights of its candidates, in which case it returns their **index**. MonteCarloX
never sees the candidates, so they may be of any type; the current state is an ordinary
candidate whose change is zero, and an index pointing back at it is the system's no-op.

For example, a Gibbs update draws directly from a model-provided conditional:

```julia
conditional(state, i) = model_specific_conditional(state, i)
sampler = GibbsSampler(rng, conditional)

for i in model_specific_coordinate_schedule()
    state[i] = select!(sampler, state, i)
end
```

## Kinetic Monte Carlo

Kinetic Monte Carlo represents a continuous-time Markov process by event rates
``r_i(x)``. Given state ``x``, the next waiting time and event satisfy
```math
\Delta t \sim \operatorname{Exp}\!\left(\sum_i r_i(x)\right),
\qquad
\Pr(i\mid x)=\frac{r_i(x)}{\sum_j r_j(x)}.
```
This is selection-based sampling at the interface level: the sampler selects an event, and adds
the waiting time to that selection. The rates may represent intrinsic dynamics or rates induced
from an equilibrium target and balance rule.

| Call | Result |
|---|---|
| `step!(sampler, source)` | `(new_time, event)`, advancing the clock to the event |
| `step!(sampler, sys)` | the same, with `sampler.source(sys)` asked for the source first |
| `step!(sampler, λ, λ_max)` | a rate varying in time, sampled exactly by thinning |
| `advance!(sampler, sys, final_time; modify!)` | run the corresponding kinetic template |

The source may be a rate vector, an event queue, or a specialized event handler; the sampler's
own `source` closure maps a system to one. `advance!` requires a `modify!` callback because only
the model knows how an event changes its state. See [Targets](targets.md#Event-rates).

Rates handed to the two-argument `step!` are held **fixed between events**. That is exact when
they change only *at* events — i.e. with the state, which is the usual case — and wrong for a
rate that varies continuously in time. The latter has its own method, which thins candidates
against a dominating `λ_max` (Lewis & Shedler 1979) and so needs no such assumption.

For fixed rates:

```julia
sampler = KineticSampler(rng)
for _ in 1:n
    t, event = step!(sampler, [0.2, 0.1])
    isnothing(event) || model_specific_apply_event!(sys, event, t)
end
```

For state-dependent rates, store the map from the system to its source and hand `step!` the
system — the closure is asked once per step, so a source may be maintained in place or rebuilt:

```julia
sampler = KineticSampler(rng, model_specific_rates)
t, event = step!(sampler, sys)
```

This is the kinetic twin of a `GibbsSampler`'s conditional: the sampler stores the caller's
closure, and MonteCarloX asks nothing of the system beyond what that closure reads.

Event times are irregular: fixed-time measurement must include all checkpoints crossed by a
waiting interval, and time averages must be weighted by the waiting time rather than by event
count.

The n-fold way uses the same kinetic sampler with rates derived from a linear log-weight and a
balance rule. See the [n-fold-way recipe](catalogue/n_fold_way.md).

## What samplers do not provide

These interfaces deliberately do not define:

- a universal state type;
- a proposal or event-application function;
- model observables;
- a universal simulation loop;
- copying or transferring model state between population members.

## API reference

```@docs
AbstractMarkovChainSampler
IndependentSampler
AbstractAcceptSampler
AbstractSelectSampler
AbstractKineticSampler
ImportanceSampling
RejectionSampling
AcceptSampler
MetropolisSampler
GlauberSampler
GibbsSampler
heat_bath_logweights
KineticSampler
MonteCarloX.NoSource
GillespieSampler
sample!
accept!
accept_logratio!
select!
step!
next_time
next_event
advance!
reset!(sampler::AbstractMarkovChainSampler)
reset!(sampler::AbstractKineticSampler)
```

### Balance functions

The rule that turns a log-weight ratio into an acceptance probability, or — for the
[n-fold way](catalogue/n_fold_way.md) — into a continuous-time rate.

```@docs
BalanceFunction
MetropolisBalance
GlauberBalance
balance
acceptance_probability
transition_rate
```
