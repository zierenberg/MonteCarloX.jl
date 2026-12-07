"""
    AbstractAcceptAlgorithm <: AbstractMarkovChainMonteCarlo

Driver family whose primitive is a **pairwise accept/reject** decision: the caller proposes a
move and [`accept!`](@ref) (or [`accept_logratio!`](@ref)) answers yes or no. A refusal re-records
the current sample rather than discarding it, which is what makes the samples a chain.

This is the type the system-level updates dispatch on — MCXSpins' `spin_flip!` /
`spin_exchange!`, MCXSoftMatter's `translate!` — so a custom accept/reject driver inherits the
entire hook chain (`propose_state` → `delta_interactions` → `accept!` → `modify!`) instead of
reimplementing it. The contract is `steps`, `accepted`, `logweight` and an `accept!` method.
"""
abstract type AbstractAcceptAlgorithm <: AbstractMarkovChainMonteCarlo end

@inline accepted(alg::AbstractAcceptAlgorithm) = getfield(alg, :accepted)
@inline _reset!(alg::AbstractAcceptAlgorithm) = _zero_counters!(alg)

"""
    MetropolisHastingsAlgorithm{E,B,RNG} <: AbstractAcceptAlgorithm

The shipped member of the [`AbstractAcceptAlgorithm`](@ref) family: a propose-and-accept
Markov-chain Monte Carlo engine. Carries a `logweight` (the target, via its
`logweight`), a [`BalanceFunction`](@ref) (the dynamics), plus `steps`/`accepted` counters. The
proposal is not stored here: it is the caller's move, which supplies coordinates to
[`accept!`](@ref) (or a whole log acceptance-ratio to [`accept_logratio!`](@ref)).

The named constructors [`MetropolisAlgorithm`](@ref) and [`GlauberAlgorithm`](@ref) pick the
balance; the target is always explicit.

Unified view of the ensemble score:
- statistical mechanics: `logweight(x) = -β E(x)`
- Bayesian inference:    `logweight(θ) = logposterior(θ)`

# Fields
- `rng::RNG`: random number generator
- `logweight::E`: the target log-weight
- `balance::B`: balance function (`MetropolisBalance`, `GlauberBalance`, …)
- `steps::Int`, `accepted::Int`: acceptance counters
"""
mutable struct MetropolisHastingsAlgorithm{E,B<:BalanceFunction,RNG<:AbstractRNG} <: AbstractAcceptAlgorithm
    rng::RNG
    logweight::E
    balance::B
    steps::Int
    accepted::Int
end

"""
    MetropolisHastingsAlgorithm(rng, logweight, balance=MetropolisBalance())

Build the engine from an `rng`, a log-weight (a bare callable is accepted), and a
[`BalanceFunction`](@ref).
"""
MetropolisHastingsAlgorithm(rng::AbstractRNG, lw, balance::BalanceFunction=MetropolisBalance()) =
    MetropolisHastingsAlgorithm(rng, _as_logweight(lw), balance, 0, 0)

"""
    balance(alg::MetropolisHastingsAlgorithm)

Return the [`BalanceFunction`](@ref) (Metropolis, Glauber, …) governing the acceptance dynamics.
"""
@inline balance(alg::MetropolisHastingsAlgorithm) = getfield(alg, :balance)

"""
    accept_logratio!(alg::MetropolisHastingsAlgorithm, logR) -> Bool

Core acceptance primitive: apply the algorithm's [`balance`](@ref) function to the log
acceptance-ratio

    logR = log( [π(x′) q(x′→x)] / [π(x) q(x→x′)] ),

update the counters, and return whether the move is accepted. This is the raw contract — the
caller owns the *whole* `logR`, so it touches neither the ensemble nor the proposal. It is the
escape hatch for a bespoke target that is not expressed as an MCX ensemble; ordinary model code
should use [`accept!`](@ref), which lets the algorithm own the ensemble (the target π) while the
model supplies coordinates and, if the proposal is asymmetric, a `correction`.
"""
@inline function accept_logratio!(alg::MetropolisHastingsAlgorithm, logR::Real)
    alg.steps += 1
    accepted = _sample_accept(alg.balance, alg.rng, logR)
    alg.accepted += accepted
    return accepted
end

"""
    accept!(alg::MetropolisHastingsAlgorithm, Δ; correction=0) -> Bool

Acceptance from a coordinate **difference** — the O(1) local `ΔE` of a spin flip, say. Needs a
linear target, since a delta does not determine the log-weight change otherwise; pass the
endpoints as `old => new` for anything else.

`correction` is the log proposal-ratio `log[q(x′→x)/q(x→x′)]` for an asymmetric move, and
carries any additive log-target factor the coordinate does not. Defaults to `0`.
"""
@inline function accept!(alg::MetropolisHastingsAlgorithm, Δ::Real; correction::Real=0)
    lw = logweight(alg)
    islinear(lw) || throw(ArgumentError(
        "accept!(alg, Δ) needs a linear log-weight, since a delta does not determine the " *
        "change otherwise; got $(typeof(lw)). Pass the endpoints: accept!(alg, old => new)."))
    # Linearity is exactly the statement that the weight AT a delta IS the change it causes,
    # so no separate delta rule is needed.
    logR = logweight(lw, Δ)
    # `correction` is the literal 0 on the default call, so `iszero` folds and the add is
    # elided — the spin fast path stays add-free.
    return accept_logratio!(alg, iszero(correction) ? logR : logR + correction)
end

"""
    accept!(alg::MetropolisHastingsAlgorithm, old => new; correction=0) -> Bool

Acceptance from the two **endpoints** of the move, `logR = ln w(new) - ln w(old)`. Works for
every target, linear or not, and drives visit recording for the adaptive ones.

Written in flow order — where the chain *is*, then where it would *go* — which reads the same
way as `reweight`'s `source => target`. See the difference form for `correction`.
"""
@inline function accept!(alg::MetropolisHastingsAlgorithm, p::Pair; correction::Real=0)
    lw = logweight(alg)
    old, new = p
    logR = logweight(lw, new) - logweight(lw, old)
    accepted = accept_logratio!(alg, iszero(correction) ? logR : logR + correction)
    if records(lw)
        record!(lw, accepted ? new : old)
    end
    return accepted
end

"""
    accept!(alg::MetropolisHastingsAlgorithm, deltas::NamedTuple; correction=0) -> Bool

Acceptance over **several observables**: what the move changes, one field per name the target
declares.

```julia
accept!(alg, (E_pair = ΔE, M2 = M2 => M2_new))
```

A field is the bare **delta** where every log-weight on that observable is linear. Where one
is not — multicanonical, Wang-Landau — a delta does not determine the weight change, so that
field carries the **endpoints** `old => new` instead: such a weight has to know where the move
lands, not only how far it moves. Mixing is the point — a Boltzmann weight on one coordinate
and a multicanonical weight on another need different things, and the fields say so per
observable.

Extra fields are ignored, so one set of deltas can serve several targets (a replica-exchange
ladder, say). A missing one is an error naming the observable. Field names live in the type,
so the lookup resolves at compile time.
"""
@inline function accept!(alg::MetropolisHastingsAlgorithm, deltas::NamedTuple; correction::Real=0)
    lw = logweight(alg)
    logR = _deltas_logratio(terms(lw), deltas)
    accepted = accept_logratio!(alg, iszero(correction) ? logR : logR + correction)
    _record_deltas!(terms(lw), deltas, accepted)
    return accepted
end

# One term's contribution. A delta is only meaningful for a linear weight; the endpoints work
# for any. Both branches are resolved from the term's type, so neither test survives codegen.
@inline function _term_logratio(t, Δ::Real)
    islinear(t) || throw(ArgumentError(
        "observable :$(obsname(t)) got a bare delta, but $(typeof(t)) is not linear; " *
        "pass the endpoints for it: ($(obsname(t)) = old => new,)"))
    return logweight(t, Δ)
end
@inline _term_logratio(t, p::Pair) = logweight(t, p.second) - logweight(t, p.first)

@inline function _deltas_logratio(ts::Tuple, deltas)
    t = first(ts)
    return _term_logratio(t, _field(t, deltas)) + _deltas_logratio(Base.tail(ts), deltas)
end
@inline _deltas_logratio(::Tuple{}, _deltas) = false

@inline function _field(t, deltas::NamedTuple)
    n = obsname(t)
    haskey(deltas, n) || throw(ArgumentError(
        "no entry for observable :$n; the move supplied $(keys(deltas))"))
    return getfield(deltas, n)
end

# An adaptive term records the coordinate it ended up at, so it needs the endpoints.
@inline _record_term!(t, p::Pair, accepted) = (record!(t, accepted ? p.second : p.first); nothing)
@inline _record_term!(t, _Δ::Real, _accepted) = nothing

@inline function _record_deltas!(ts::Tuple, deltas, accepted)
    t = first(ts)
    records(t) && _record_term!(t, _field(t, deltas), accepted)
    _record_deltas!(Base.tail(ts), deltas, accepted)
    return nothing
end
@inline _record_deltas!(::Tuple{}, _deltas, _accepted) = nothing

# A positional Tuple was the old protocol: position-coupled, so a reordered target silently
# mis-routes. The named form is the replacement.
accept!(::MetropolisHastingsAlgorithm, ::Tuple; correction::Real=0) = throw(ArgumentError(
    "a positional tuple is not supported — name the observables: " *
    "accept!(alg, (E = ΔE, M2 = M2 => M2_new))"))

# Arity 3 was `accept!(alg, new, old)` — NEW first, the opposite order to `old => new`. An
# inverted logR samples the wrong distribution in silence, so this is a hard error rather than
# a deprecation.
accept!(::MetropolisHastingsAlgorithm, ::Any, ::Any; correction::Real=0) = throw(ArgumentError(
    "accept!(alg, new, old) is gone. Write accept!(alg, old => new) — note the order is " *
    "reversed: the pair reads in flow order, where the chain is => where it would go."))

#### Named dynamics: the classic points in ensemble × balance space ####

"""
    MetropolisAlgorithm(rng, ensemble)

Metropolis-dynamics sampler: the engine with [`MetropolisBalance`](@ref). The target is always
explicit — write `MetropolisAlgorithm(rng, BoltzmannEnsemble(β = β))`. Metropolis–Hastings needs
no separate type: an asymmetric proposal folds into the `correction` keyword of
[`accept!`](@ref).
"""
MetropolisAlgorithm(rng::AbstractRNG, ensemble) =
    MetropolisHastingsAlgorithm(rng, ensemble, MetropolisBalance())

"""
    GlauberAlgorithm(rng, ensemble)

Glauber-dynamics sampler: the engine with [`GlauberBalance`](@ref) (logistic acceptance). For a
two-state local update this coincides with single-site heat bath.
"""
GlauberAlgorithm(rng::AbstractRNG, ensemble) =
    MetropolisHastingsAlgorithm(rng, ensemble, GlauberBalance())
