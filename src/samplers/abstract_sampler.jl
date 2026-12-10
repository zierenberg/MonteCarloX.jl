"""
    AbstractSampler

Base type of every sampler: the component that makes the draw or the decision. A sampler
carries its RNG and counters, a target-based one also its log-weight. The state and the moves
belong to the caller.

A sampler is not an algorithm. A named method — multicanonical, parallel tempering,
replica-exchange Wang-Landau — is a sampler combined with a target, possibly a
[`Population`](@ref), and the caller's moves. That combination has no type; it is a
recipe, catalogued in the documentation.

    AbstractSampler
    ├─ IndependentSampler               independent draws       independent.jl
    │                                   (importance or rejection mode)
    └─ AbstractMarkovChainSampler       a chain                 markov_chain.jl
         ├─ AbstractAcceptSampler       accept!                 accept.jl
         │    └─ MetropolisHastingsSampler
         └─ AbstractSelectSampler       select!                 select.jl
              ├─ GibbsSampler
              ├─ HeatBathSampler
              └─ AbstractKineticSampler  + a waiting time       kinetic.jl
                   └─ Gillespie
"""
abstract type AbstractSampler end

"""
    steps(sampler) -> Int

Total number of attempted updates, or of events for a continuous-time sampler.
"""
@inline steps(sampler::AbstractSampler) = getfield(sampler, :steps)

"""
    logweight(sampler::AbstractSampler)

The target carried by the sampler — the log-weight whose ratio defines the acceptance. It is
callable, so `logweight(sampler)(x)` is the log weight at `x`. Undefined for a sampler whose rates
*are* the model, such as [`Gillespie`](@ref).
"""
@inline logweight(sampler::AbstractSampler) = getfield(sampler, :logweight)

function Base.:(==)(a::T, b::T) where {T<:AbstractSampler}
    all(getfield(a, f) == getfield(b, f) for f in fieldnames(T))
end

"""
    accepted(sampler) -> Int

Number of accepted moves or candidates. Defined for accept/reject chain samplers and
[`RejectionSampling`](@ref), not for candidate selection or importance sampling.
"""
function accepted end

"""
    acceptance_rate(sampler)

Fraction of accepted moves or candidates, `accepted / steps` (`0.0` before any step). Under
[`RejectionSampling`](@ref) this estimates `Z_target / M` for a normalized proposal; under the
accept family it is a mixing diagnostic.
"""
acceptance_rate(sampler::AbstractSampler) = steps(sampler) > 0 ? accepted(sampler) / steps(sampler) : 0.0

# Counter reset. Every sampler has `steps`; a family that also counts acceptances overrides
# `_reset!` with `_zero_counters!`. Adaptive targets layer their own `reset!` on top.
@inline _reset!(sampler::AbstractSampler) = (setfield!(sampler, :steps, 0); nothing)
@inline function _zero_counters!(sampler::AbstractSampler)
    setfield!(sampler, :steps, 0)
    setfield!(sampler, :accepted, 0)
    return nothing
end
