"""
    AbstractSampler

Base type of MonteCarloX samplers. A sampler performs the stochastic draw or decision.
Combined with a target, and optionally coordinated through a [`Population`](@ref), it specifies a
model-agnostic algorithm.

A sampler carries its RNG, counters, and target-based state, but not a model-specific system or
move set. Combining the target and sampler with a system and executing the corresponding flow
produces a simulation.

    AbstractSampler
    ├─ IndependentSampler               independent draws       independent.jl
    │                                   (importance or rejection mode)
    └─ AbstractMarkovChainSampler       a chain                 markov_chain.jl
         ├─ AbstractAcceptSampler       accept!                 accept.jl
         │    └─ AcceptSampler
         ├─ AbstractSelectSampler       select!                 select.jl
         │    └─ GibbsSampler
         └─ AbstractKineticSampler      step!, with a clock     kinetic.jl
              └─ KineticSampler
"""
abstract type AbstractSampler end
function Base.:(==)(a::T, b::T) where {T<:AbstractSampler}
    all(getfield(a, f) == getfield(b, f) for f in fieldnames(T))
end

"""
    steps(sampler) -> Int

Total number of attempted updates, or of events for a continuous-time sampler.
"""
@inline steps(sampler::AbstractSampler) = getfield(sampler, :steps)

"""
    accepted(sampler) -> Int

Number of moves or candidates taken. Counted by the accept family and by
[`IndependentSampler`](@ref), which keeps every proposal under importance sampling and the
accepted ones under rejection sampling. Candidate selection has nothing to accept and refuses.
"""
@inline function accepted(sampler::AbstractSampler)
    hasfield(typeof(sampler), :accepted) || throw(ArgumentError(
        """$(nameof(typeof(sampler))) carries no accepted counter: it selects among candidates,
        so every step takes one. Ask steps(sampler) instead."""))
    return getfield(sampler, :accepted)
end

"""
    acceptance_rate(sampler)

Fraction of accepted moves or candidates, `accepted / steps` (`0.0` before any step). Under
[`RejectionSampling`](@ref) this estimates `Z_target / M` for a normalized proposal; under the
accept family it is a mixing diagnostic; under importance sampling it is `1`, since nothing is
rejected.
"""
function acceptance_rate(sampler::AbstractSampler)
    a, n = accepted(sampler), steps(sampler)
    return n > 0 ? a / n : 0.0
end

# Every sampler counts steps; only the accept family and rejection sampling also count moves
# taken. `hasfield` is a type-level query, so the branch folds away.
@inline function _reset!(sampler::AbstractSampler)
    setfield!(sampler, :steps, 0)
    hasfield(typeof(sampler), :accepted) && setfield!(sampler, :accepted, 0)
    return nothing
end

"""
    logweight(sampler::AbstractSampler)

The target carried by the sampler — the log-weight whose ratio defines the acceptance. It is
callable, so `logweight(sampler)(x)` is the log weight at `x`. Undefined for a sampler whose rates
*are* the model, such as [`KineticSampler`](@ref).
"""
@inline function logweight(sampler::AbstractSampler)
    hasfield(typeof(sampler), :logweight) || throw(ArgumentError(
        """$(nameof(typeof(sampler))) carries no target: its dynamics come from the model -- rates,
        or a conditional the caller supplies -- so there is no log-weight to read."""))
    return getfield(sampler, :logweight)
end
