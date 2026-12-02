"""
    MetropolisHastingsAlgorithm{E,B,RNG} <: AbstractMarkovChainMonteCarlo

Propose-and-accept Markov-chain Monte Carlo engine. Carries a `logweight` (the target, via its
`logweight`), a [`BalanceFunction`](@ref) (the dynamics), plus `steps`/`accepted` counters. The
proposal is not stored here: it is the caller's move, which supplies coordinates to
[`accept!`](@ref) (or a whole log acceptance-ratio to [`accept_logratio!`](@ref)).

The named constructors [`MetropolisAlgorithm`](@ref), [`GlauberAlgorithm`](@ref),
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

# Arity 3 was `accept!(alg, new, old)` — NEW first, the opposite order to `old => new`. An
# inverted logR samples the wrong distribution in silence, so this is a hard error rather than
# a deprecation.
accept!(::MetropolisHastingsAlgorithm, ::Any, ::Any; correction::Real=0) = throw(ArgumentError(
    "accept!(alg, new, old) is gone. Write accept!(alg, old => new) — note the order is " *
    "reversed: the pair reads in flow order, where the chain is => where it would go."))

# ── Named dynamics: the classic points in ensemble × balance space ────────────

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
