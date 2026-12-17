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
    foreach(reset!, filter(isadaptive, logweight_terms(logweight(sampler))))
    return nothing
end

#### Reaching the target through the sampler ####

"""
    logweight(sampler, obs::Symbol)

The log-weight acting on `obs`, which is their sum where several terms do. Errors if none does.
"""
function logweight(sampler::AbstractSampler, obs::Symbol)
    sel = filter(t -> observable(t) === obs, logweight_terms(logweight(sampler)))
    isempty(sel) && throw(ArgumentError(
        "no log-weight on :$obs; observables are $(observables(logweight(sampler)))"))
    return reduce(+, sel)
end

function _adaptive_logweight(sampler::AbstractMarkovChainSampler,
                             obs::Union{Nothing,Symbol}=nothing)
    adaptive = filter(isadaptive, logweight_terms(logweight(sampler)))
    isempty(adaptive) && throw(ArgumentError(
        "$(typeof(sampler)) carries no adaptive log-weight"))
    if obs === nothing
        length(adaptive) == 1 || throw(ArgumentError(
            "target carries adaptive log-weights on $(map(observable, adaptive)); name one, " *
            "e.g. Histogram(sampler, :$(observable(first(adaptive))))"))
        return only(adaptive)
    end
    selected = filter(t -> observable(t) === obs, adaptive)
    isempty(selected) && throw(ArgumentError(
        ":$obs is not adaptive; it carries no statistics"))
    length(selected) == 1 || throw(ArgumentError(
        "$(length(selected)) adaptive log-weights act on :$obs"))
    return only(selected)
end

StatsBase.Histogram(sampler::AbstractMarkovChainSampler) =
    StatsBase.Histogram(_adaptive_logweight(sampler))
StatsBase.Histogram(sampler::AbstractMarkovChainSampler, obs::Symbol) =
    StatsBase.Histogram(_adaptive_logweight(sampler, obs))

"""
    isadaptive(sampler) -> Bool

Whether the sampler.s target carries an adaptive log-weight.
"""
isadaptive(sampler::AbstractMarkovChainSampler) = isadaptive(logweight(sampler))
