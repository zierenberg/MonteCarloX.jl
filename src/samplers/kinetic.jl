"""
    AbstractKineticSampler <: AbstractSelectSampler

Continuous-time selection: [`step!`](@ref) draws a waiting time and the event that fires, and
advances `time(sampler)`. Carries `steps` and `time`; [`Gillespie`](@ref) is the shipped member.

One sampler serves every continuous-time algorithm, because the algorithm is in the **source**:
a scalar rate, a rate vector, an [`AbstractEventHandlerRate`](@ref) (an
[`EventRateTree`](@ref) for the n-fold way, where a step touches few rates), an
[`EventQueue`](@ref) of scheduled times, or a function of time returning one of these. The
n-fold rates themselves come from the same [`BalanceFunction`](@ref) as Metropolis, read as a
rate through [`transition_rate`](@ref) instead of a probability.
"""
abstract type AbstractKineticSampler <: AbstractSelectSampler end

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

#### The sampler ####

"""
    KineticSampler(rng, [event_source]) <: AbstractKineticSampler

The continuous-time sampler: an `rng`, a clock, a step counter, and the callable that answers
*where the events come from*. `sampler.event_source(sys)` is asked **once per step**, so a system
whose rates depend on its state may rebuild them; it defaults to the [`event_source`](@ref)
protocol function, while [`GillespieSampler`](@ref) stores a fixed source instead.

The algorithm is the source, not the sampler: a scalar rate, a rate vector, an
[`AbstractEventHandlerRate`](@ref) (an [`EventRateTree`](@ref) for the n-fold way), an
[`EventQueue`](@ref) of scheduled times, or a function of time returning one of these.

The contract is `steps`, `time` and an `event_source` field, which `step!(sampler, sys)` asks for
a source.
"""
mutable struct KineticSampler{RNG<:AbstractRNG,F} <: AbstractKineticSampler
    rng::RNG
    event_source::F
    steps::Int
    time::Float64
end
KineticSampler(rng::AbstractRNG, event_source = event_source) =
    KineticSampler(rng, event_source, 0, 0.0)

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

A `source` is a scalar rate, a rate vector, an [`AbstractEventHandlerRate`](@ref), a time-ordered
[`AbstractEventHandlerTime`](@ref), or a function of time returning one of these — the kinetic
twin of handing [`accept!`](@ref) the numbers. Anything else is taken as a **system** and passed
to the sampler's `event_source`, the twin of [`select!`](@ref) handing a state to the conditional
the sampler owns. [`advance!`](@ref) is then a loop over `step!(sampler, sys)`.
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

# Time-dependent rates: `rates_at_time(time(sampler))` returns any of the sources above.
step!(sampler::AbstractKineticSampler, rates_at_time::Function) =
    step!(sampler, rates_at_time(time(sampler)))

# Anything else is a system: the sampler owns the map from it to a source, as a Gibbs sampler
# owns its conditional. The methods above are more specific, so a raw source never comes here.
step!(sampler::AbstractKineticSampler, sys) = step!(sampler, sampler.event_source(sys))

# Commit a drawn step: move the clock to `t_new`, count it, and report an exhausted source as
# (Inf, nothing). `step!` is the primitive -- `advance!` is only a loop over it.
@inline function _commit!(sampler::AbstractKineticSampler, t_new, event)
    sampler.steps += 1
    set_time!(sampler, t_new)
    return isfinite(t_new) ? (t_new, event) : (Inf, nothing)
end

"""
    step!(sampler::KineticSampler) -> (t, event)

Draw from a fixed source, as [`GillespieSampler`](@ref) stores it. A sampler whose source is the
system protocol has nothing to draw from without a system.
"""
step!(sampler::KineticSampler{<:AbstractRNG,<:Returns}) =
    step!(sampler, sampler.event_source(nothing))
step!(sampler::KineticSampler) = throw(ArgumentError(
    """this sampler takes its source from the system, so step! needs one: step!(sampler, src),
    or advance!(sampler, sys, t; modify!)."""))

#### System protocol ####

"""
    event_source(sys) -> Union{AbstractVector, AbstractEventHandler, Function}

The event source of system `sys`, supplied by the model. Raw sources — a rate vector, an event
handler, a function of time — pass through unchanged.
"""
function event_source end

event_source(sys::Union{Number,AbstractVector,AbstractEventHandler,Function}) = sys

"""
    observe!(sys, event, t)

Observe `sys` at time `t`, BEFORE [`modify!`](@ref) applies the event, so observables can be
weighted by the elapsed time into continuous-time averages. A no-op by default, and distinct
from `measure!`, which records into a `Measurements` container.
"""
observe!(sys, event, t) = nothing

# `advance!` is a template over `step!`; a model that does not use the event_source/modify!
# adapters drives `step!` from its own loop instead.

"""
    advance!(sampler::AbstractKineticSampler, sys, total_time;
             modify!, t0=0, observe!=observe!, ckpt=nothing, checkpoint_interval=nothing)

Run `sys` under `sampler` until `total_time`. Per step:

1. `step!`      — ask `sampler.event_source(sys)` and draw the next event from it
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
    first_source = sampler.event_source(sys)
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
