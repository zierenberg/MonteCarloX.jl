"""
    AbstractKineticSampler <: AbstractMarkovChainSampler

Continuous-time family, whose primitive is [`step!`](@ref): one call draws a waiting time and
the event that fires, and advances `time(sampler)`. Carries `steps` and `time`;
[`KineticSampler`](@ref) is the shipped member.

The clock is what distinguishes this family from its siblings, not the draw. An accept sampler
answers yes or no on one proposal, a select sampler says which candidate is taken, and a kinetic
sampler says *which event fires and when* -- the state sequence is still a Markov chain, now
indexed by time rather than by step.

One sampler serves every continuous-time algorithm, because the algorithm is in the **source**:
a scalar rate, a rate vector, an [`AbstractEventHandlerRate`](@ref) (an [`EventRateTree`](@ref)
for the n-fold way, where a step touches few rates), or an [`EventQueue`](@ref) of scheduled
times. A rate that varies with time takes the three-argument [`step!`](@ref), which thins. The
n-fold rates themselves come from the same [`BalanceFunction`](@ref) as Metropolis, read as a
rate through [`transition_rate`](@ref) instead of a probability.
"""
abstract type AbstractKineticSampler <: AbstractMarkovChainSampler end

"""
    time(sampler) -> Float64

Current simulation time.
"""
Base.time(sampler::AbstractKineticSampler) = sampler.time

"""
    set_time!(sampler, t)

Set the simulation time.
"""
set_time!(sampler::AbstractKineticSampler, t::Number) = (sampler.time = Float64(t))

"""
    reset!(sampler::AbstractKineticSampler)

Zero `steps` and `time`.
"""
function reset!(sampler::AbstractKineticSampler)
    sampler.steps = 0
    set_time!(sampler, 0.0)
    return nothing
end

# Its rates are the model, so there is no target to carry and nothing in it to adapt. Stated
# here because the generic on AbstractMarkovChainSampler would reach for a log-weight.
isadaptive(::AbstractKineticSampler) = false

#### The sampler ####

"""
    NoSource

The source slot of a [`KineticSampler`](@ref) built without one: no map from a system to its
events, so whatever is handed over must already *be* a source. A real source passes through; a
system reports both ways out, rather than raising a `MethodError` somewhere below.
"""
struct NoSource end

(::NoSource)(source::Union{Number,AbstractVector,AbstractEventHandler}) = source

(::NoSource)(x) = throw(ArgumentError(
    """this sampler holds no source, so step! cannot turn a ::$(typeof(x)) into events. Either
    hand the events over directly -- step!(sampler, rates) -- or store the map from your system
    to them: KineticSampler(rng, sys -> sys.rates)."""))

"""
    KineticSampler(rng, [source]) <: AbstractKineticSampler

The continuous-time sampler: an `rng`, a clock, a step counter, and the callable that answers
*where the events come from*. `sampler.source(sys)` is asked **once per step**, so a system
whose rates depend on its state may rebuild them.

The source is the caller's closure, as a [`GibbsSampler`](@ref)'s conditional is — MonteCarloX
asks nothing of a system beyond what that closure reads:

```julia
kmc = KineticSampler(rng, sys -> sys.rates)   # maintained in place by the model
kmc = KineticSampler(rng, sys -> [sys.μ * sys.I, sys.λ * sys.I * sys.S])  # rebuilt per step
kmc = KineticSampler(rng)                     # no source: hand step! the events itself
```

The algorithm is the source, not the sampler: a scalar rate, a rate vector, an
[`AbstractEventHandlerRate`](@ref) (an [`EventRateTree`](@ref) for the n-fold way), or an
[`EventQueue`](@ref) of scheduled times. Time-dependent rates go to the three-argument
[`step!`](@ref), which thins against a dominating rate.

The contract is `steps`, `time` and a `source` field, which `step!(sampler, sys)` asks for a
source.
"""
mutable struct KineticSampler{RNG<:AbstractRNG,F} <: AbstractKineticSampler
    rng::RNG
    source::F
    steps::Int
    time::Float64
end
KineticSampler(rng::AbstractRNG, source = NoSource()) =
    KineticSampler(rng, source, 0, 0.0)

"""
    GillespieSampler(rng, rates)

Gillespie's stochastic simulation algorithm, the direct method: a [`KineticSampler`](@ref) over a
fixed rate source — a rate vector or an [`AbstractEventHandlerRate`](@ref) — so `step!(sampler)`
needs no system. A source whose rates change in place is fine; the sampler holds a reference.
"""
GillespieSampler(rng::AbstractRNG, rates::Union{AbstractVector,AbstractEventHandlerRate}) =
    KineticSampler(rng, Returns(rates))

#### Waiting times ####

"""
    next_time(rng, rate::Number) -> Float64
    

Waiting time of a homogeneous Poisson event stream with total `rate` (`Inf` for rate ≤ 0).
"""
function next_time(rng::AbstractRNG, rate::Number)::Float64
    rate > 0 || return Inf
    return randexp(rng) / rate
end

"""
    next_time(rng, rate::Function, rate_upper::Real) -> Float64

Waiting time of an inhomogeneous Poisson stream with instantaneous rate `rate(dt)`, by thinning
against a dominating constant `rate_upper ≥ rate(dt)`.

`rate` is read in **elapsed** time: `dt = 0` is now, because the caller owns the clock here. The
three-argument [`step!`](@ref) is the same algorithm in absolute time, for a sampler that owns
one. A `rate` that vanishes identically over the remaining interval never produces a candidate
to accept, so the loop does not terminate; bound the run by time, not by events.
"""
function next_time(rng::AbstractRNG, rate::Function, rate_upper::Real)::Float64
    rate_upper > 0 || return Inf
    dt = 0.0
    while true
        dt += next_time(rng, rate_upper)
        if rand(rng) < rate(dt) / rate_upper
            return dt
        end
    end
end

#### One step: waiting time + event ####

"""
    step!(sampler::AbstractKineticSampler, source) -> (t, event)
    step!(sampler::AbstractKineticSampler, sys) -> (t, event)

Draw one event and advance to it, returning the new time and the event; an exhausted source
(total rate ≤ 0, empty queue) returns `(Inf, nothing)`.

A `source` is a scalar rate, a rate vector, an [`AbstractEventHandlerRate`](@ref), or a
time-ordered [`AbstractEventHandlerTime`](@ref) — the kinetic twin of handing [`accept!`](@ref)
the numbers. Rates are held fixed between events, which is exact when they change only *at*
events, i.e. with the state; a rate that varies continuously in time needs the three-argument
form below.

Anything else is taken as a **system** and passed to the sampler's `source`, the twin of
[`select!`](@ref) handing a state to the conditional the sampler owns. [`advance!`](@ref) is
then a loop over `step!(sampler, sys)`.
"""
@inline step!(sampler::AbstractKineticSampler, rate::Number) =
    _commit!(sampler, time(sampler) + next_time(sampler.rng, rate), 1)

@inline function step!(sampler::AbstractKineticSampler,
                       source::Union{AbstractVector,AbstractEventHandlerRate})
    dt = next_time(sampler.rng, total_rate(source))
    return _commit!(sampler, time(sampler) + dt,
                     isfinite(dt) ? next_event(sampler.rng, source) : nothing)
end

# A scheduled event SETS the clock rather than shifting it: the queue carries the time itself, so
# adding a delta to the sampler's clock would be wrong whenever the two are not already in step.
function step!(sampler::AbstractKineticSampler, queue::AbstractEventHandlerTime)
    length(queue) > 0 || return _commit!(sampler, Inf, nothing)
    event_time, event = popfirst!(queue)
    set_time!(queue, event_time)
    return _commit!(sampler, event_time, event)
end

# Anything else is a system: the sampler owns the map from it to a source, as a Gibbs sampler
# owns its conditional. The methods above are more specific, so a raw source never comes here.
step!(sampler::AbstractKineticSampler, sys) = step!(sampler, sampler.source(sys))

"""
    step!(sampler, rate, rate_upper) -> (t, event)

Draw one event from a rate that **varies with time**, exactly, by thinning (Lewis & Shedler
1979): propose candidates from a homogeneous stream at the dominating rate `rate_upper`, and
keep one with probability `rate(t) / rate_upper`.

`rate(t)` is read in **absolute** time, since the sampler owns the clock — the opposite of
[`next_time`](@ref)'s elapsed-time argument. Both `rate` and `rate_upper` are either scalars or
vectors over the same channels; in the vector form candidates are thinned against
`sum(rate_upper)` and the channel is then drawn from the rates at the accepted time.

`rate_upper ≥ rate(t)` must hold for every `t` the run reaches. It cannot be checked, and a
violated bound silently biases the process toward low-rate stretches. A rate that vanishes
identically never produces a candidate to accept, so bound such a run by time, not by events.

```julia
kmc = KineticSampler(rng)
while time(kmc) < T
    t, channel = step!(kmc, t -> [0.6 + 0.3sin(t), 0.7 + 0.2cos(t)], [1.0, 1.0])
end
```
"""
function step!(sampler::AbstractKineticSampler, rate, rate_upper::Real)
    t0 = time(sampler)
    dt = next_time(sampler.rng, elapsed -> rate(t0 + elapsed), rate_upper)
    return _commit!(sampler, t0 + dt, isfinite(dt) ? 1 : nothing)
end

# Vector-valued: thin on the total, then pick the channel from the rates already evaluated at the
# accepted time -- the one place the candidate's rates are worth keeping rather than recomputing.
function step!(sampler::AbstractKineticSampler, rates, rates_upper::AbstractVector)
    total_upper = sum(rates_upper)
    total_upper > 0 || return _commit!(sampler, Inf, nothing)
    t0 = time(sampler)
    dt = 0.0
    while true
        dt += next_time(sampler.rng, total_upper)
        current = rates(t0 + dt)
        if rand(sampler.rng) * total_upper < sum(current)
            return _commit!(sampler, t0 + dt, next_event(sampler.rng, current))
        end
    end
end

# Commit a drawn step: move the clock to `t_new`, count it, and report an exhausted source as
# (Inf, nothing). `step!` is the primitive -- `advance!` is only a loop over it.
@inline function _commit!(sampler::AbstractKineticSampler, t_new, event)
    sampler.steps += 1
    set_time!(sampler, t_new)
    return isfinite(t_new) ? (t_new, event) : (Inf, nothing)
end

"""
    step!(sampler::KineticSampler) -> (t, event)

Draw from a fixed source, as [`GillespieSampler`](@ref) stores it. A sampler whose source reads a
system has nothing to draw from without one.
"""
step!(sampler::KineticSampler{<:AbstractRNG,<:Returns}) =
    step!(sampler, sampler.source(nothing))
step!(sampler::KineticSampler) = throw(ArgumentError(
    """this sampler takes its source from the system, so step! needs one: step!(sampler, sys),
    or advance!(sampler, sys, t; modify!)."""))

#### System protocol ####

"""
    observe!(sys, event, t)

Observe `sys` at time `t`, BEFORE [`modify!`](@ref) applies the event, so observables can be
weighted by the elapsed time into continuous-time averages. A no-op by default, and distinct
from `measure!`, which records into a `Measurements` container.
"""
observe!(sys, event, t) = nothing

# `advance!` is a template over `step!`; a model that does not use the source/modify! adapters
# drives `step!` from its own loop instead.

"""
    advance!(sampler::AbstractKineticSampler, sys, total_time;
             modify!, t0=0, observe!=observe!, ckpt=nothing, checkpoint_interval=nothing)

Run `sys` under `sampler` until `total_time`. Per step:

1. `step!`      — ask `sampler.source(sys)` and draw the next event from it
2. `observe!`   — observe before modification: `observe!(sys, event, t)`
3. `modify!`    — apply the event:             `modify!(sys, event, t)`
4. optional checkpoint every `checkpoint_interval` steps (`ckpt::CheckpointSession`)

Returns the final time, stopping early if the source is exhausted. `modify!(sys, event, t)` is
required and applies the event; `observe!` is optional.
"""
function advance!(
    sampler::AbstractKineticSampler,
    sys,
    total_time;
    modify!,
    t0 = 0.0,
    observe! = observe!,
    ckpt = nothing,
    checkpoint_interval = nothing,
)
    set_time!(sampler, t0)
    first_source = sampler.source(sys)
    first_source isa AbstractEventHandlerTime && set_time!(first_source, time(sampler))

    while time(sampler) < total_time
        t_new, event = step!(sampler, sys)
        isnothing(event) && return time(sampler)
        observe!(sys, event, t_new)
        modify!(sys, event, t_new)
        if !isnothing(ckpt) && !isnothing(checkpoint_interval) &&
           sampler.steps % checkpoint_interval == 0
            checkpoint!(ckpt; step=sampler.steps)
        end
    end
    return time(sampler)
end
