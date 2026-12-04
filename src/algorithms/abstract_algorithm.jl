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
  Wang-Landau, …), which carries a `logweight`, a `balance`, and `steps`/`accepted` counters;
- direct conditional samplers such as [`HeatBathAlgorithm`](@ref), which carry a `logweight` and `steps`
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
instead of reimplementing it. The contract is `steps`, `accepted`, `logweight` and an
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
    logweight(alg::AbstractAlgorithm)

The target carried by the algorithm — the log-weight whose ratio defines the acceptance. It is
callable, so `logweight(alg)(x)` is the log weight at `x`.
"""
@inline logweight(alg::AbstractAlgorithm) = getfield(alg, :logweight)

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

Zero the update counters and clear every adaptive histogram. The learned weights survive —
only the statistics gathered since the last reset are discarded.
"""
@inline function reset!(alg::AbstractMarkovChainMonteCarlo)
    _reset!(alg)
    foreach(reset!, filter(records, terms(logweight(alg))))
    return nothing
end

#### Reaching the target through the algorithm ####
#
# The adaptation lives in the log-weight, but callers talk to the algorithm. The unnamed forms
# are defined only while the target has a single observable — the same rule as `accept!(alg, Δ)`
# and `coef(lw)`. Once it spans several, naming the observable is the only honest spelling, even
# where the compiler could guess.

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
