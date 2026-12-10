"""
    IndependentSampler(rng, proposal => target; logM=nothing)
    IndependentSampler(rng, proposal, target; logM=nothing)

Draw from `proposal` with no memory of the previous draw, and correct for the mismatch with
`target`: by weighting every draw ([`ImportanceSampling`](@ref), the default) or by keeping a
draw with probability `w(x)/M` ([`RejectionSampling`](@ref), selected by passing `logM`). The
two are modes of one sampler, not two samplers -- they share the ratio
`logweight(target, x) - logweight(proposal, x)` and differ only in what they do with it.

`sample!(sampler, n)` performs `n > 0` proposal attempts. The proposal must be normalized, support
`rand(rng, proposal)` and the log-weight protocol, and cover the target's support.

Distributions are evaluated via their log-density; bare callables return log-weights, not
densities. For rejection sampling, `logM` must be a finite global upper bound on
`logweight(target, x) - logweight(proposal, x)`. Checking draws can detect a violation but
cannot prove the bound.

This is the one sampler family with no `AbstractSampler` subtype of its own: there is a single
member, and nothing dispatches on the family. Add the abstract type when a second one arrives.
"""
mutable struct IndependentSampler{RNG<:AbstractRNG,P,S,T,M} <: AbstractSampler
    rng::RNG
    proposal::P
    source::S
    target::T
    logM::M
    steps::Int
    accepted::Int
end

function IndependentSampler(rng::AbstractRNG, proposal, target; logM::Union{Nothing,Real}=nothing)
    logM === nothing || isfinite(logM) || throw(ArgumentError("logM must be finite"))
    return IndependentSampler(rng, proposal, _as_logweight(proposal), _as_logweight(target), logM, 0, 0)
end
IndependentSampler(rng::AbstractRNG, (proposal, target)::Pair; kwargs...) =
    IndependentSampler(rng, proposal, target; kwargs...)

"""
    ImportanceSampling(rng, proposal => target)
    ImportanceSampling(rng, proposal, target)

Construct an [`IndependentSampler`](@ref) in importance mode: `sample!` returns every proposal
together with its importance weight.
"""
ImportanceSampling(rng::AbstractRNG, proposal, target) = IndependentSampler(rng, proposal, target)
ImportanceSampling(rng::AbstractRNG, pair::Pair) = IndependentSampler(rng, pair)

"""
    RejectionSampling(rng, proposal => target; logM)
    RejectionSampling(rng, proposal, target; logM)

Construct an [`IndependentSampler`](@ref) in rejection mode: `sample!` returns accepted target
draws only. `logM` must be a finite, global envelope bound.
"""
RejectionSampling(rng::AbstractRNG, proposal, target; logM::Real) =
    IndependentSampler(rng, proposal, target; logM)
RejectionSampling(rng::AbstractRNG, pair::Pair; logM::Real) =
    IndependentSampler(rng, pair; logM)

@inline logweight(sampler::IndependentSampler) = sampler.target

function _proposal_logratio(source, target, x)
    logq = logweight(source, x)
    logp = logweight(target, x)
    isfinite(logq) || throw(ArgumentError("proposal log-density must be finite at a sampled point"))
    (isfinite(logp) || logp == -Inf) ||
        throw(ArgumentError("target log-weight must be finite or -Inf at a sampled point"))
    return logp - logq
end

"""
    sample!(sampler::IndependentSampler, n)

Perform `n > 0` independent proposal attempts. Importance sampling returns
`(samples, importance_weights)`. Rejection sampling returns accepted samples (possibly none)
and throws if a sampled point violates the envelope.
"""
function StatsBase.sample!(sampler::IndependentSampler, n::Integer)
    n > 0 || throw(ArgumentError("number of proposal attempts must be positive"))
    xs = [rand(sampler.rng, sampler.proposal) for _ in 1:n]
    return _sample!(sampler, xs)
end

function _sample!(sampler::IndependentSampler{R,P,S,T,Nothing}, xs) where {R,P,S,T}
    logw = [_proposal_logratio(sampler.source, sampler.target, x) for x in xs]
    largest = maximum(logw)
    largest == -Inf && throw(ArgumentError("all importance weights are zero"))
    isfinite(largest) || throw(ArgumentError("importance log-weights must be finite or -Inf"))
    iw = ImportanceWeights(logw)
    sampler.steps += length(xs)
    return xs, iw
end

function _sample!(sampler::IndependentSampler{R,P,S,T,M}, xs) where {R,P,S,T,M<:Real}
    keep = falses(length(xs))
    for (i, x) in enumerate(xs)
        logweight_ratio = _proposal_logratio(sampler.source, sampler.target, x)
        logratio = logweight_ratio - sampler.logM
        isnan(logratio) && throw(ArgumentError("invalid rejection log-ratio"))
        logratio > 0 && throw(ArgumentError(
            "rejection envelope violated at x = $x: logtarget - logproposal = $logweight_ratio exceeds logM = $(sampler.logM)"))
        sampler.steps += 1
        keep[i] = log(rand(sampler.rng)) < logratio
        sampler.accepted += keep[i]
    end
    return xs[keep]
end

@inline accepted(sampler::IndependentSampler{R,P,S,T,M}) where {R,P,S,T,M<:Real} = sampler.accepted
@inline _reset!(sampler::IndependentSampler) = _zero_counters!(sampler)
reset!(sampler::IndependentSampler) = _reset!(sampler)
