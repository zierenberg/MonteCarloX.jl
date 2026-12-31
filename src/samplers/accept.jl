"""
    AbstractAcceptSampler <: AbstractMarkovChainSampler

Sampler family whose primitive is a **pairwise accept/reject** decision: the caller proposes a
move and [`accept!`](@ref) (or [`accept_logratio!`](@ref)) answers yes or no. A refusal re-records
the current sample rather than discarding it, which is what makes the samples a chain.
"""
abstract type AbstractAcceptSampler <: AbstractMarkovChainSampler end


"""
    AcceptSampler{LW,B,RNG} <: AbstractAcceptSampler

The shipped member of the [`AbstractAcceptSampler`](@ref) family: a propose-and-accept
Markov-chain Monte Carlo engine. Carries a `logweight` (the target, via its
`logweight`), a [`BalanceFunction`](@ref) (the dynamics), plus `steps`/`accepted` counters. The
proposal is not stored here: it is the caller's move, which supplies coordinates to
[`accept!`](@ref) (or a whole log acceptance-ratio to [`accept_logratio!`](@ref)).

The named constructors [`MetropolisSampler`](@ref) and [`GlauberSampler`](@ref) pick the
balance; the target is always explicit.

Unified view of the ensemble score:
- statistical mechanics: `logweight(x) = -β E(x)`
- Bayesian inference:    `logweight(θ) = logposterior(θ)`

# Fields
- `rng::RNG`: random number generator
- `logweight::LW`: the target log-weight
- `balance::B`: balance function (`MetropolisBalance`, `GlauberBalance`, …)
- `steps::Int`, `accepted::Int`: acceptance counters
"""
mutable struct AcceptSampler{LW,B<:BalanceFunction,RNG<:AbstractRNG} <: AbstractAcceptSampler
    rng::RNG
    logweight::LW
    balance::B
    steps::Int
    accepted::Int
end

"""
    AcceptSampler(rng, logweight, balance)

Build the engine from an `rng`, a log-weight (a bare callable is accepted), and a
[`BalanceFunction`](@ref).
"""
AcceptSampler(rng::AbstractRNG, lw, balance::BalanceFunction) =
    AcceptSampler(rng, _as_logweight(lw), balance, 0, 0)

"""
    balance(sampler::AcceptSampler)

Return the [`BalanceFunction`](@ref) (Metropolis, Glauber, …) governing the acceptance dynamics.
"""
@inline balance(sampler::AcceptSampler) = getfield(sampler, :balance)

# Out of line: the message never belongs in the inlined hot path, and a NaN ratio is always a bug
# -- `-Inf - (-Inf)`, a chain outside the region its log-weight allows. Left alone it rejects every
# proposal and reports an acceptance rate of zero, having still consumed the random draws.
@noinline _throw_nan_logratio() = throw(ArgumentError(
    "acceptance log-ratio is NaN, so every proposal would be rejected with nothing reported. " *
    "The usual cause is `-Inf - (-Inf)`: both endpoints forbidden, because the chain is outside " *
    "the region its log-weight allows. Start it inside -- see `allowed`."))

"""
    accept_logratio!(sampler::AcceptSampler, logR) -> Bool

Core acceptance primitive: apply the sampler's [`balance`](@ref) function to the log
acceptance-ratio

    logR = log( [π(x′) q(x′→x)] / [π(x) q(x→x′)] ),

update the counters, and return whether the move is accepted.

A `NaN` ratio is an error, not a rejection. It means `-Inf - (-Inf)`: both endpoints forbidden,
because the chain is outside the region its log-weight allows -- a hard window, a box, a `-Inf`
bin. Rejecting it would turn away every proposal and still report an acceptance rate of zero, so
it throws instead. Starting inside is the caller's job; [`allowed`](@ref) says where that is.
"""
@inline function accept_logratio!(sampler::AcceptSampler, logR::Real)
    isnan(logR) && _throw_nan_logratio()
    sampler.steps += 1
    accepted = _sample_accept(sampler.balance, sampler.rng, logR)
    sampler.accepted += accepted
    return accepted
end

"""
    accept!(sampler, Δ; correction=0) -> Bool
    accept!(sampler, old => new; correction=0) -> Bool
    accept!(sampler, changes::NamedTuple; correction=0) -> Bool

Decide one proposed move: build the log acceptance-ratio, hand it to
[`accept_logratio!`](@ref), and return whether the move is taken. The three forms differ only in
what the caller is able to say about the change.

| Form | What it carries | Requirement |
|------|-----------------|-------------|
| `Δ` | a coordinate **difference**, the O(1) local `ΔE` of a local update | the target must be linear |
| `old => new` | both **endpoints** of the move | any target; also drives visit recording |
| `(E = ΔE, M2 = m => m_new)` | one field per observable the target declares | per field, as above |

A bare delta cannot determine the weight change unless the weight is linear, so a nonlinear
term -- multicanonical, Wang-Landau -- takes the endpoints instead: it has to know where the
move lands, not only how far it moves. In the named form that choice is made per observable,
which is the point of it — a Boltzmann weight on one coordinate and a multicanonical weight on
another need different things, and the fields say so. Extra fields are ignored, so one set of
changes can serve several targets, such as a replica-exchange schedule; a missing one is an error
naming the observable. Field names live in the type, so each lookup resolves at compile time.

`correction` is the log proposal-ratio `log[q(x′→x)/q(x→x′)]` of an asymmetric move, and carries
any additive log-target factor the coordinate does not. It defaults to `0`.
"""
@inline function accept!(sampler::AcceptSampler, Δ::Real; correction::Real=0)
    lw = logweight(sampler)
    islinear(lw) || throw(ArgumentError(
        "accept!(sampler, Δ) needs a linear log-weight, since a delta does not determine the " *
        "change otherwise; got $(typeof(lw)). Pass the endpoints: accept!(sampler, old => new)."))
    logR = logweight(lw, Δ)
    return accept_logratio!(sampler, iszero(correction) ? logR : logR + correction)
end

@inline function accept!(sampler::AcceptSampler, p::Pair; correction::Real=0)
    lw = logweight(sampler)
    old, new = p
    logR = logweight(lw, new) - logweight(lw, old)
    accepted = accept_logratio!(sampler, iszero(correction) ? logR : logR + correction)
    _record!(logweight_terms(lw), accepted ? new : old)
    return accepted
end

@inline function accept!(sampler::AcceptSampler, changes::NamedTuple; correction::Real=0)
    lw_terms = logweight_terms(logweight(sampler))
    logR = _logratio(lw_terms, changes)
    accepted = accept_logratio!(sampler, iszero(correction) ? logR : logR + correction)
    _record!(lw_terms, changes, accepted)
    return accepted
end

@inline function _logratio(terms::Tuple, changes)
    term = first(terms)
    return _term_logratio(term, _field(term, changes)) + _logratio(Base.tail(terms), changes)
end
@inline _logratio(::Tuple{}, _changes) = false
@inline _term_logratio(t, p::Pair) = logweight(t, p.second) - logweight(t, p.first)
@inline function _term_logratio(t, Δ::Real)
    islinear(t) || throw(ArgumentError(
        "observable :$(observable(t)) got a bare delta, but $(typeof(t)) is not linear; " *
        "pass the endpoints for it: ($(observable(t)) = old => new,)"))
    return logweight(t, Δ)
end

@inline function _field(term, changes::NamedTuple)
    obs = observable(term)
    haskey(changes, obs) || throw(ArgumentError(
        "no entry for observable :$obs; the move supplied $(keys(changes))"))
    return getfield(changes, obs)
end

@inline function _record!(terms::Tuple, changes, accepted)
    term = first(terms)
    isadaptive(term) && _record_term!(term, _field(term, changes), accepted)
    _record!(Base.tail(terms), changes, accepted)
    return nothing
end
@inline _record!(::Tuple{}, _changes, _accepted) = nothing
@inline _record_term!(term, _Δ::Real, _accepted) = nothing
@inline _record_term!(term, p::Pair, accepted) = (record!(term, accepted ? p.second : p.first); nothing)

@inline function _record!(terms::Tuple, x)
    term = first(terms)
    isadaptive(term) && record!(term, _coordinate(term, x))
    _record!(Base.tail(terms), x)
    return nothing
end
@inline _record!(::Tuple{}, _x) = nothing

#### Named dynamics: the classic points in ensemble × balance space ####

"""
    MetropolisSampler(rng, ensemble)

Metropolis-dynamics sampler: the engine with [`MetropolisBalance`](@ref). The target is always
explicit — write `MetropolisSampler(rng, BoltzmannEnsemble(β = β))`. Metropolis–Hastings needs
no separate type: an asymmetric proposal folds into the `correction` keyword of
[`accept!`](@ref).
"""
MetropolisSampler(rng::AbstractRNG, ensemble) =
    AcceptSampler(rng, ensemble, MetropolisBalance())

"""
    GlauberSampler(rng, ensemble)

Glauber-dynamics sampler: the engine with [`GlauberBalance`](@ref) (logistic acceptance). For a
two-state local update this coincides with single-site heat bath.
"""
GlauberSampler(rng::AbstractRNG, ensemble) =
    AcceptSampler(rng, ensemble, GlauberBalance())
