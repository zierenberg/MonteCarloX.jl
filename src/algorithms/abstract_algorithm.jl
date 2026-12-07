"""
    AbstractAlgorithm

Base type for all Monte Carlo algorithms. An algorithm carries a random number generator, the
log-weight it targets, and its counters; the state and the move belong to the caller.

    AbstractAlgorithm
    ├─ AbstractDirectSampling          independent draws      direct_sampling.jl
    │    └─ RejectionSampling
    └─ AbstractMarkovChainMonteCarlo   a chain                markov_chain_monte_carlo.jl
         ├─ AbstractAcceptAlgorithm    accept!                accept.jl
         │    └─ MetropolisHastingsAlgorithm
         └─ AbstractSelectAlgorithm    select!                select.jl
              ├─ HeatBathAlgorithm
              └─ AbstractKineticMonteCarlo                    kinetic_monte_carlo.jl
                   └─ Gillespie
"""
abstract type AbstractAlgorithm end

"""
    steps(alg) -> Int

Total number of attempted updates, or of events for a continuous-time driver.
"""
@inline steps(alg::AbstractAlgorithm) = getfield(alg, :steps)

"""
    logweight(alg::AbstractAlgorithm)

The target carried by the algorithm — the log-weight whose ratio defines the acceptance. It is
callable, so `logweight(alg)(x)` is the log weight at `x`. Undefined for a driver whose rates
*are* the model, such as [`Gillespie`](@ref).
"""
@inline logweight(alg::AbstractAlgorithm) = getfield(alg, :logweight)

function Base.:(==)(a::T, b::T) where {T<:AbstractAlgorithm}
    all(getfield(a, f) == getfield(b, f) for f in fieldnames(T))
end

"""
    accepted(alg) -> Int

Number of accepted moves. Counterpart of [`steps`](@ref), defined by the families whose decision
can fail — the accept family and [`AbstractDirectSampling`](@ref). A selection cannot be refused,
so the select family has no such counter.
"""
function accepted end

"""
    acceptance_rate(alg)

Fraction of accepted moves, `accepted / steps` (`0.0` before any step). Under
[`RejectionSampling`](@ref) this estimates `Z_target / Z_envelope`; under the accept family it is
a mixing diagnostic.
"""
acceptance_rate(alg::AbstractAlgorithm) = steps(alg) > 0 ? accepted(alg) / steps(alg) : 0.0

# Counter reset. Every driver has `steps`; a family that also counts acceptances overrides
# `_reset!` with `_zero_counters!`. Adaptive targets layer their own `reset!` on top.
@inline _reset!(alg::AbstractAlgorithm) = (setfield!(alg, :steps, 0); nothing)
@inline function _zero_counters!(alg::AbstractAlgorithm)
    setfield!(alg, :steps, 0)
    setfield!(alg, :accepted, 0)
    return nothing
end
