"""
    AbstractAlgorithm

Base type for all Monte Carlo algorithms.
"""
abstract type AbstractAlgorithm end

"""
    AbstractMarkovChainMonteCarlo <: AbstractAlgorithm

Umbrella type for all Markov-chain Monte Carlo algorithms. This is the whole category, so it
covers both readings of a Markov chain:

- the accept/reject engine [`MetropolisHastingsAlgorithm`](@ref) (Metropolis, Glauber, Multicanonical,
  Wang-Landau, …), which carries an `ensemble`, a `balance`, and `steps`/`accepted` counters;
- direct conditional samplers such as [`HeatBathAlgorithm`](@ref), which carry an `ensemble` and `steps`
  but no accept step (no `accepted` counter).

The accept/reject interface (`accept!`, `acceptance_rate`) therefore lives on the concrete
`MetropolisHastingsAlgorithm`, not here, so conditional samplers do not inherit a meaningless counter.
"""
abstract type AbstractMarkovChainMonteCarlo <: AbstractAlgorithm end

"""
    AbstractAcceptAlgorithm <: AbstractMarkovChainMonteCarlo

Driver family whose primitive is a **pairwise accept/reject** decision: the caller proposes a
move and [`accept!`](@ref) (or [`accept_logratio!`](@ref)) answers yes or no. Members carry
`steps`/`accepted` counters, so [`acceptance_rate`](@ref) is defined here for the whole family.

This is the type the system-level updates dispatch on — MCXSpins' `spin_flip!` /
`spin_exchange!`, MCXSoftMatter's `translate!` — so a custom accept/reject driver inherits the
entire hook chain (`propose_state` → `delta_sys` → `delta_energy` → `accept!` → `modify!`)
instead of reimplementing it. The contract is `steps`, `accepted`, `ensemble` and an
`accept!` method.
"""
abstract type AbstractAcceptAlgorithm <: AbstractMarkovChainMonteCarlo end

"""
    AbstractSelectAlgorithm <: AbstractMarkovChainMonteCarlo

Driver family whose primitive is **candidate selection**: rather than accepting or rejecting
one proposal, the sampler is handed the weights of all local candidates and returns the one
that is taken. Heat bath / Gibbs ([`HeatBathAlgorithm`](@ref)) is the shipped member;
Suwa-Todo belongs to the same family and needs no new type.

There is no accept step and hence no `accepted` counter — which is why this is a sibling of
[`AbstractAcceptAlgorithm`](@ref) rather than a subtype of it.
"""
abstract type AbstractSelectAlgorithm <: AbstractMarkovChainMonteCarlo end

"""
    AbstractKineticMonteCarlo <: AbstractAlgorithm

Base type for continuous-time kinetic Monte Carlo algorithms.
"""
abstract type AbstractKineticMonteCarlo <: AbstractAlgorithm end

"""
    steps(alg::AbstractAlgorithm) -> Int

Return the total number of attempted updates/events for an algorithm.
Algorithm implementations must provide this method.
"""
function steps(alg::AbstractAlgorithm)
    throw(ArgumentError("steps(::$(typeof(alg))) is not implemented; all algorithms must expose update counters"))
end

@inline steps(alg::AbstractMarkovChainMonteCarlo) = getfield(alg, :steps)
@inline steps(alg::AbstractKineticMonteCarlo) = getfield(alg, :steps)

"""
    ensemble(alg::AbstractMarkovChainMonteCarlo)

Return the ensemble object carried by an MCMC algorithm — the object whose `logweight` defines
the acceptance.
"""
@inline ensemble(alg::AbstractMarkovChainMonteCarlo) = getfield(alg, :ensemble)

"""
    logweight(alg::AbstractMarkovChainMonteCarlo)

Return the algorithm's ensemble as a logweight callable. Equivalent to `logweight(ensemble(alg))`.
"""
@inline logweight(alg::AbstractMarkovChainMonteCarlo) = logweight(ensemble(alg))

function Base.:(==)(a::T, b::T) where {T<:AbstractAlgorithm}
    all(getfield(a, f) == getfield(b, f) for f in fieldnames(T))
end

"""
    accepted(alg::AbstractAcceptAlgorithm) -> Int

Number of accepted moves. Counterpart of [`steps`](@ref); only the accept/reject family has
one, which is what makes [`acceptance_rate`](@ref) meaningful for it alone.
"""
@inline accepted(alg::AbstractAcceptAlgorithm) = getfield(alg, :accepted)

"""
    acceptance_rate(alg::AbstractAcceptAlgorithm)

Fraction of accepted moves, `accepted / steps` (`0.0` before any step).
"""
acceptance_rate(alg::AbstractAcceptAlgorithm) =
    steps(alg) > 0 ? accepted(alg) / steps(alg) : 0.0

# Counter reset, shared by the whole umbrella: every driver has `steps`, only the
# accept/reject family also has `accepted`. Adaptive ensembles layer their own `reset!` on
# top (clearing the histogram) and call `_reset!` for the counters.
@inline function _reset!(alg::AbstractMarkovChainMonteCarlo)
    setfield!(alg, :steps, 0)
    return nothing
end
@inline function _reset!(alg::AbstractAcceptAlgorithm)
    setfield!(alg, :steps, 0)
    setfield!(alg, :accepted, 0)
    return nothing
end

"""
    reset!(alg::AbstractMarkovChainMonteCarlo)

Zero the update counters. Universal across drivers, so callers never need to guard with
`hasmethod`.
"""
@inline reset!(alg::AbstractMarkovChainMonteCarlo) = _reset!(alg)
