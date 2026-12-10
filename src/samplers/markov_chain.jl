"""
    AbstractMarkovChainSampler <: AbstractSampler

Markov-chain samplers: each sample is conditioned on the previous one. The category splits once,
by the primitive of the update:

| Family | Primitive | Decides | Counters |
|--------|-----------|---------|----------|
| [`AbstractAcceptSampler`](@ref) | [`accept!`](@ref) | yes/no on one proposal | `steps`, `accepted` |
| [`AbstractSelectSampler`](@ref) | [`select!`](@ref) | which candidate is taken | `steps` |

The target is not part of the split: Multicanonical and Wang-Landau are the same engine with an
adaptive log-weight, reached through the accessors below.
"""
abstract type AbstractMarkovChainSampler <: AbstractSampler end

"""
    reset!(sampler::AbstractMarkovChainSampler)

Zero the update counters and clear every adaptive histogram. The learned weights survive — only
the statistics gathered since the last reset are discarded.
"""
@inline function reset!(sampler::AbstractMarkovChainSampler)
    _reset!(sampler)
    foreach(reset!, filter(records, terms(logweight(sampler))))
    return nothing
end

#### Reaching the target through the sampler ####

@inline _single_observable(sampler) =
    allequal(observables(logweight(sampler))) ? nothing : throw(ArgumentError(
        "this target spans $(observables(logweight(sampler))); name the observable, " *
        "e.g. histogram(sampler, :$(first(observables(logweight(sampler)))))"))

"""
    logweight(sampler, obs::Symbol)

The log-weight acting on `obs`. Errors if there is none, or more than one.
"""
function logweight(sampler::AbstractSampler, obs::Symbol)
    sel = filter(t -> obsname(t) === obs, terms(logweight(sampler)))
    isempty(sel) && throw(ArgumentError(
        "no log-weight on :$obs; observables are $(observables(logweight(sampler)))"))
    length(sel) == 1 || throw(ArgumentError(
        "$(length(sel)) log-weights act on :$obs; reach them with terms(logweight(sampler))"))
    return only(sel)
end

_recorders(sampler::AbstractMarkovChainSampler) = filter(records, terms(logweight(sampler)))

function _recorder(sampler::AbstractMarkovChainSampler)
    _single_observable(sampler)
    rec = _recorders(sampler)
    isempty(rec) && throw(ArgumentError("$(typeof(sampler)) carries no adaptive log-weight"))
    return only(rec)
end

function _recorder(sampler::AbstractMarkovChainSampler, obs::Symbol)
    lw = logweight(sampler, obs)
    records(lw) || throw(ArgumentError(":$obs is not adaptive; it carries no statistics"))
    return lw
end

for f in (:histogram, :visited, :gain, :table, :support)
    @eval $f(sampler::AbstractMarkovChainSampler) = $f(_recorder(sampler))
    @eval $f(sampler::AbstractMarkovChainSampler, obs::Symbol) = $f(_recorder(sampler, obs))
end

set_gain!(sampler::AbstractMarkovChainSampler, value::Real) = set_gain!(_recorder(sampler), value)
set_gain!(sampler::AbstractMarkovChainSampler, obs::Symbol, value::Real) =
    set_gain!(_recorder(sampler, obs), value)
update_gain!(sampler::AbstractMarkovChainSampler; kwargs...) =
    update_gain!(_recorder(sampler); kwargs...)
update_gain!(sampler::AbstractMarkovChainSampler, obs::Symbol; kwargs...) =
    update_gain!(_recorder(sampler, obs); kwargs...)
set_logweight!(sampler::AbstractMarkovChainSampler, args...; kwargs...) =
    set_logweight!(_recorder(sampler), args...; kwargs...)

"""
    records(sampler) -> Bool

Whether the sampler.s target carries an adaptive log-weight.
"""
records(sampler::AbstractMarkovChainSampler) = records(logweight(sampler))

"""
    update_logweight!(sampler; kwargs...)
    update_logweight!(sampler, obs::Symbol; kwargs...)

Refine the adaptive log-weight. The unnamed form needs a single-observable target.
"""
update_logweight!(sampler::AbstractMarkovChainSampler; kwargs...) =
    update_logweight!(_recorder(sampler); kwargs...)
update_logweight!(sampler::AbstractMarkovChainSampler, obs::Symbol; kwargs...) =
    update_logweight!(_recorder(sampler, obs); kwargs...)
