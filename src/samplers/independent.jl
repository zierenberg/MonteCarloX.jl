"""
    IndependentSampler(rng, proposal => target; logM=nothing)

Draw from `proposal` with no memory of the previous draw and correct for the mismatch with
`target`: by weighting every draw ([`ImportanceSampling`](@ref), the default) or by keeping one
with probability `w(x)/M` ([`RejectionSampling`](@ref), selected by passing `logM`). The two
modes share the ratio `logweight(target, x) - logweight(proposal, x)` and differ only in what
they do with it.

`sample!(sampler, n)` performs `n > 0` attempts. The proposal must be normalized, support
`rand(rng, proposal)` and cover the target's support. A `Distribution` is read through its
log-density, a bare callable as a log-weight. For rejection sampling `logM` must be a finite
upper bound on the ratio -- sampling can refute such a bound, never prove it.
"""
mutable struct IndependentSampler{RNG<:AbstractRNG,P,S,T,M} <: AbstractSampler
    rng::RNG
    proposal::P                # drawn from with rand(rng, proposal)
    logweight_proposal::S      # the same proposal as a log-weight, coerced once for the ratio
    logweight_target::T
    logM::M
    steps::Int
    accepted::Int
end

function IndependentSampler(rng::AbstractRNG, (proposal, target)::Pair;
                           logM::Union{Nothing,Real}=nothing)
    logM === nothing || isfinite(logM) || throw(ArgumentError("logM must be finite"))
    return IndependentSampler(rng, proposal, _as_logweight(proposal), _as_logweight(target),
                              logM, 0, 0)
end

"""
    ImportanceSampling(rng, proposal => target)

Construct an [`IndependentSampler`](@ref) in importance mode: `sample!` returns every proposal
together with its importance weight.
"""
ImportanceSampling(rng::AbstractRNG, pair::Pair) = IndependentSampler(rng, pair)

"""
    RejectionSampling(rng, proposal => target; logM)

Construct an [`IndependentSampler`](@ref) in rejection mode: `sample!` returns accepted target
draws only. `logM` must be a finite, global envelope bound.
"""
RejectionSampling(rng::AbstractRNG, pair::Pair; logM::Real) =
    IndependentSampler(rng, pair; logM)

@inline logweight(sampler::IndependentSampler) = sampler.logweight_target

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
    logw = [_proposal_logratio(sampler.logweight_proposal, sampler.logweight_target, x) for x in xs]
    largest = maximum(logw)
    largest == -Inf && throw(ArgumentError("all importance weights are zero"))
    isfinite(largest) || throw(ArgumentError("importance log-weights must be finite or -Inf"))
    iw = ImportanceWeights(logw)
    sampler.steps += length(xs)
    sampler.accepted += length(xs)      # importance keeps every proposal, weighted
    return xs, iw
end

function _sample!(sampler::IndependentSampler{R,P,S,T,M}, xs) where {R,P,S,T,M<:Real}
    keep = falses(length(xs))
    for (i, x) in enumerate(xs)
        logweight_ratio = _proposal_logratio(sampler.logweight_proposal,
                                             sampler.logweight_target, x)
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

reset!(sampler::IndependentSampler) = _reset!(sampler)
