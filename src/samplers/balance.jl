"""
    BalanceFunction

Choice of Markov-chain dynamics: the map `f` from a log acceptance-ratio

    logR = log( [π(x′) q(x′→x)] / [π(x) q(x→x′)] )

to what the chain does with the proposal. One `f` has two readings, one per time convention:
[`acceptance_probability`](@ref) is the discrete-time accept/reject probability that
[`accept!`](@ref) draws against, [`transition_rate`](@ref) the continuous-time rate that kinetic
Monte Carlo (the n-fold way) accumulates. This single object is the whole of a
"Metropolis-or-Glauber" choice, in place of separate accept rules plus a hard-coded n-fold rate.

Members must satisfy detailed balance, which is their defining property:

    f(logR) / f(-logR) = exp(logR)

[`MetropolisBalance`](@ref) reads `min(1, exp(logR))` (Metropolis 1953, Hastings 1970),
[`GlauberBalance`](@ref) reads `σ(logR) = 1 / (1 + exp(-logR))` (Glauber, equivalently Barker
1965).
"""
abstract type BalanceFunction end

"""
    acceptance_probability(balance, logR) -> Float64

The discrete-time reading of `balance`: the probability with which [`accept!`](@ref) takes a
move whose log acceptance-ratio is `logR`. Each member defines it; see [`BalanceFunction`](@ref).
"""
function acceptance_probability end

"""
    transition_rate(balance, logR) -> Float64

The continuous-time reading of `balance`: the rate kinetic Monte Carlo accumulates for a move
whose log acceptance-ratio is `logR`. Equal to [`acceptance_probability`](@ref) for the shipped
members; the separate name marks the convention and leaves room for rates above 1.
"""
@inline transition_rate(balance::BalanceFunction, logR::Real) = acceptance_probability(balance, logR)
# One accept/reject decision, drawing a single `rand` against the probability above.
@inline _sample_accept(balance::BalanceFunction, rng::AbstractRNG, logR::Real) =
    rand(rng) < acceptance_probability(balance, logR)

"""
    MetropolisBalance <: BalanceFunction

Metropolis rule `f(logR) = min(1, exp(logR))`: always accept an uphill move (`logR ≥ 0`),
otherwise accept with probability `exp(logR)`.
"""
struct MetropolisBalance <: BalanceFunction end
@inline acceptance_probability(::MetropolisBalance, logR::Real) = logR ≥ 0 ? 1.0 : exp(logR)
# Consumes NO rand on logR>0, preserving historical Metropolis stream and zero-overhead spin fast path.
@inline _sample_accept(::MetropolisBalance, rng::AbstractRNG, logR::Real) =
    logR > 0 || rand(rng) < exp(logR)

"""
    GlauberBalance <: BalanceFunction

Glauber / Barker rule `f(logR) = 1 / (1 + exp(-logR)) = σ(logR)` (the logistic sigmoid). For a
two-state local update this coincides with single-site heat bath.
"""
struct GlauberBalance <: BalanceFunction end
@inline acceptance_probability(::GlauberBalance, logR::Real) = logistic(logR)