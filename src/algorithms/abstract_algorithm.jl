"""
    AbstractAlgorithm

Base type for Monte Carlo algorithms. Drivers carry their RNG and counters; target-based drivers
also carry log-weights. State and moves belong to the caller.

    AbstractAlgorithm
    ├─ AbstractSampling                independent draws      sample.jl
    │    └─ DirectSampling             importance or rejection
    └─ AbstractMarkovChainMonteCarlo   a chain                markov_chain_monte_carlo.jl
         ├─ AbstractAcceptAlgorithm    accept!                accept.jl
         │    └─ MetropolisHastingsAlgorithm
         └─ AbstractSelectAlgorithm    select!                select.jl
              ├─ GibbsAlgorithm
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

Number of accepted moves or candidates. Defined for accept/reject chain drivers and
[`RejectionSampling`](@ref), not for candidate selection or importance sampling.
"""
function accepted end

"""
    acceptance_rate(alg)

Fraction of accepted moves or candidates, `accepted / steps` (`0.0` before any step). Under
[`RejectionSampling`](@ref) this estimates `Z_target / M` for a normalized proposal; under the
accept family it is a mixing diagnostic.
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
