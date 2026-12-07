"""
    AbstractMarkovChainMonteCarlo <: AbstractAlgorithm

Markov-chain samplers: each sample is conditioned on the previous one. The category splits once,
by the primitive of the update:

| Family | Primitive | Decides | Counters |
|--------|-----------|---------|----------|
| [`AbstractAcceptAlgorithm`](@ref) | [`accept!`](@ref) | yes/no on one proposal | `steps`, `accepted` |
| [`AbstractSelectAlgorithm`](@ref) | [`select!`](@ref) | which candidate is taken | `steps` |

The target is not part of the split: Multicanonical and Wang-Landau are the same engine with an
adaptive log-weight, reached through the accessors below.
"""
abstract type AbstractMarkovChainMonteCarlo <: AbstractAlgorithm end

"""
    reset!(alg::AbstractMarkovChainMonteCarlo)

Zero the update counters and clear every adaptive histogram. The learned weights survive — only
the statistics gathered since the last reset are discarded.
"""
@inline function reset!(alg::AbstractMarkovChainMonteCarlo)
    _reset!(alg)
    foreach(reset!, filter(records, terms(logweight(alg))))
    return nothing
end

#### Reaching the target through the algorithm ####

@inline _single_observable(alg) =
    allequal(observables(logweight(alg))) ? nothing : throw(ArgumentError(
        "this target spans $(observables(logweight(alg))); name the observable, " *
        "e.g. histogram(alg, :$(first(observables(logweight(alg)))))"))

"""
    logweight(alg, obs::Symbol)

The log-weight acting on `obs`. Errors if there is none, or more than one.
"""
function logweight(alg::AbstractAlgorithm, obs::Symbol)
    sel = filter(t -> obsname(t) === obs, terms(logweight(alg)))
    isempty(sel) && throw(ArgumentError(
        "no log-weight on :$obs; observables are $(observables(logweight(alg)))"))
    length(sel) == 1 || throw(ArgumentError(
        "$(length(sel)) log-weights act on :$obs; reach them with terms(logweight(alg))"))
    return only(sel)
end

_recorders(alg::AbstractMarkovChainMonteCarlo) = filter(records, terms(logweight(alg)))

function _recorder(alg::AbstractMarkovChainMonteCarlo)
    _single_observable(alg)
    rec = _recorders(alg)
    isempty(rec) && throw(ArgumentError("$(typeof(alg)) carries no adaptive log-weight"))
    return only(rec)
end

function _recorder(alg::AbstractMarkovChainMonteCarlo, obs::Symbol)
    lw = logweight(alg, obs)
    records(lw) || throw(ArgumentError(":$obs is not adaptive; it carries no statistics"))
    return lw
end

for f in (:histogram, :visited, :modification_factor, :table, :support)
    @eval $f(alg::AbstractMarkovChainMonteCarlo) = $f(_recorder(alg))
    @eval $f(alg::AbstractMarkovChainMonteCarlo, obs::Symbol) = $f(_recorder(alg, obs))
end

set_modification_factor!(alg::AbstractMarkovChainMonteCarlo, logf::Real) =
    set_modification_factor!(_recorder(alg), logf)
set_modification_factor!(alg::AbstractMarkovChainMonteCarlo, obs::Symbol, logf::Real) =
    set_modification_factor!(_recorder(alg, obs), logf)
set_logweight!(alg::AbstractMarkovChainMonteCarlo, args...; kwargs...) =
    set_logweight!(_recorder(alg), args...; kwargs...)

"""
    records(alg) -> Bool

Whether the algorithm's target carries an adaptive log-weight.
"""
records(alg::AbstractMarkovChainMonteCarlo) = records(logweight(alg))

"""
    update_logweight!(alg; kwargs...)
    update_logweight!(alg, obs::Symbol; kwargs...)

Refine the adaptive log-weight. The unnamed form needs a single-observable target.
"""
update_logweight!(alg::AbstractMarkovChainMonteCarlo; kwargs...) =
    update_logweight!(_recorder(alg); kwargs...)
update_logweight!(alg::AbstractMarkovChainMonteCarlo, obs::Symbol; kwargs...) =
    update_logweight!(_recorder(alg, obs); kwargs...)
