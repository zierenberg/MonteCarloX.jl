"""
    AbstractSampling <: AbstractAlgorithm

Independent proposal sampling. `sample!(alg, n)` performs `n` proposal attempts (`n > 0`).
"""
abstract type AbstractSampling <: AbstractAlgorithm end

"""
    DirectSampling(rng, proposal => target; logM=nothing)
    DirectSampling(rng, proposal, target; logM=nothing)

Draw independent proposals and evaluate their importance weights for `target`. With `logM`,
use rejection sampling instead. The proposal must be normalized, support `rand(rng, proposal)`
and the log-weight protocol, and cover the target's support.

Distributions are evaluated via their log-density; bare callables return log-weights, not
densities. For rejection sampling, `logM` must be a finite global upper bound on
`logweight(target, x) - logweight(proposal, x)`. Checking draws can detect a violation but
cannot prove the bound.
"""
mutable struct DirectSampling{RNG<:AbstractRNG,P,S,T,M} <: AbstractSampling
    rng::RNG
    proposal::P
    source::S
    target::T
    logM::M
    steps::Int
    accepted::Int
end

function DirectSampling(rng::AbstractRNG, proposal, target; logM::Union{Nothing,Real}=nothing)
    logM === nothing || isfinite(logM) || throw(ArgumentError("logM must be finite"))
    return DirectSampling(rng, proposal, _as_logweight(proposal), _as_logweight(target), logM, 0, 0)
end
DirectSampling(rng::AbstractRNG, (proposal, target)::Pair; kwargs...) =
    DirectSampling(rng, proposal, target; kwargs...)

"""
    ImportanceSampling(rng, proposal => target)
    ImportanceSampling(rng, proposal, target)

Construct a [`DirectSampling`](@ref) sampler that returns proposals and importance weights.
"""
ImportanceSampling(rng::AbstractRNG, proposal, target) = DirectSampling(rng, proposal, target)
ImportanceSampling(rng::AbstractRNG, pair::Pair) = DirectSampling(rng, pair)

"""
    RejectionSampling(rng, proposal => target; logM)
    RejectionSampling(rng, proposal, target; logM)

Construct a [`DirectSampling`](@ref) sampler that returns accepted target draws.
`logM` must be a finite, global envelope bound.
"""
RejectionSampling(rng::AbstractRNG, proposal, target; logM::Real) =
    DirectSampling(rng, proposal, target; logM)
RejectionSampling(rng::AbstractRNG, pair::Pair; logM::Real) =
    DirectSampling(rng, pair; logM)

@inline logweight(alg::DirectSampling) = alg.target

function _proposal_logratio(source, target, x)
    logq = logweight(source, x)
    logp = logweight(target, x)
    isfinite(logq) || throw(ArgumentError("proposal log-density must be finite at a sampled point"))
    (isfinite(logp) || logp == -Inf) ||
        throw(ArgumentError("target log-weight must be finite or -Inf at a sampled point"))
    return logp - logq
end

"""
    sample!(alg::DirectSampling, n)

Perform `n > 0` independent proposal attempts. Importance sampling returns
`(samples, importance_weights)`. Rejection sampling returns accepted samples (possibly none)
and throws if a sampled point violates the envelope.
"""
function StatsBase.sample!(alg::DirectSampling, n::Integer)
    n > 0 || throw(ArgumentError("number of proposal attempts must be positive"))
    xs = [rand(alg.rng, alg.proposal) for _ in 1:n]
    return _sample!(alg, xs)
end

function _sample!(alg::DirectSampling{R,P,S,T,Nothing}, xs) where {R,P,S,T}
    logw = [_proposal_logratio(alg.source, alg.target, x) for x in xs]
    largest = maximum(logw)
    largest == -Inf && throw(ArgumentError("all importance weights are zero"))
    isfinite(largest) || throw(ArgumentError("importance log-weights must be finite or -Inf"))
    iw = ImportanceWeights(logw)
    alg.steps += length(xs)
    return xs, iw
end

function _sample!(alg::DirectSampling{R,P,S,T,M}, xs) where {R,P,S,T,M<:Real}
    keep = falses(length(xs))
    for (i, x) in enumerate(xs)
        logweight_ratio = _proposal_logratio(alg.source, alg.target, x)
        logratio = logweight_ratio - alg.logM
        isnan(logratio) && throw(ArgumentError("invalid rejection log-ratio"))
        logratio > 0 && throw(ArgumentError(
            "rejection envelope violated at x = $x: logtarget - logproposal = $logweight_ratio exceeds logM = $(alg.logM)"))
        alg.steps += 1
        keep[i] = log(rand(alg.rng)) < logratio
        alg.accepted += keep[i]
    end
    return xs[keep]
end

@inline accepted(alg::DirectSampling{R,P,S,T,M}) where {R,P,S,T,M<:Real} = alg.accepted
@inline _reset!(alg::DirectSampling) = _zero_counters!(alg)
reset!(alg::DirectSampling) = _reset!(alg)
