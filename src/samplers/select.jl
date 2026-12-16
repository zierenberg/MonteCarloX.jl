"""
    AbstractSelectSampler <: AbstractMarkovChainSampler

Sampler family whose primitive is **candidate selection**: rather than judging one proposal, the
sampler is handed the weights of every candidate and returns the one that is taken. There is
nothing to refuse, hence no `accepted` counter — which is why this is a sibling of
[`AbstractAcceptSampler`](@ref) rather than a subtype of it.

[`GibbsSampler`](@ref) selects from user-provided conditionals; [`HeatBathSampler`](@ref)
constructs a discrete conditional from local observable changes. [`AbstractKineticSampler`](@ref)
adds a waiting time to event selection.

The contract is `steps` and a [`select!`](@ref) method. A target is optional: Gillespie's rates
are the model, so it carries no `logweight`.
"""
abstract type AbstractSelectSampler <: AbstractMarkovChainSampler end

"""
    GibbsSampler(rng, conditional)

Draw a coordinate or block from a user-provided conditional. `conditional(state, i)` returns
either an object sampleable with `rand(rng, distribution)`, or a named tuple
`(states = ..., logweight = ...)`. In the latter form, states and log-weights are
nonempty tuples or vectors of equal length. All states must have the same concrete type,
as must all log-weights. Vectors must have concrete element types. Log-weights must be
finite or `-Inf`, with at least one finite value; a common additive offset does not affect
selection probabilities.

The provider is responsible for returning the conditional of the intended joint target.
The sampler does not own or modify the state.
"""
mutable struct GibbsSampler{RNG<:AbstractRNG,C} <: AbstractSelectSampler
    rng::RNG
    conditional::C
    steps::Int
end

GibbsSampler(rng::AbstractRNG, conditional) = GibbsSampler(rng, conditional, 0)

"""
    select!(sampler::GibbsSampler, state, i)

Draw from `sampler.conditional(state, i)`, count one update, and return the selected value.
The caller applies it, including when it equals the current value.
"""
function select!(sampler::GibbsSampler, state, i)
    selected = _conditional_draw(sampler.rng, sampler.conditional(state, i))
    sampler.steps += 1
    return selected
end

@inline _conditional_draw(rng, distribution) = rand(rng, distribution)

@inline _conditional_draw(rng, result::NamedTuple{(:states, :logweight)}) =
    _weighted_draw(rng, result.states, result.logweight)

@inline _logweight_difference(a::Real, b::Real) = b - a
@inline _logweight_difference(a::Signed, b::Signed) = float(widen(b) - widen(a))
@inline _logweight_difference(a::Unsigned, b::Unsigned) =
    b >= a ? float(widen(b) - widen(a)) : -float(widen(a) - widen(b))

@inline function _weighted_draw(rng, states::NTuple{2,S},
                                logweight::NTuple{2,W}) where {S,W<:Real}
    lw1, lw2 = logweight
    isfinite(max(lw1, lw2)) ||
        throw(ArgumentError("conditional logweight must be finite or -Inf, with at least one finite value"))
    difference = _logweight_difference(lw1, lw2)
    r = rand(rng)
    w = exp(difference)
    if isfinite(w)
        first_selected = r * (1 + w) < 1
    else
        # Reverse the ratio when exp(difference) overflows.
        w = exp(-difference)
        first_selected = r * (1 + w) < w
    end
    return first_selected ? states[1] : states[2]
end

function _weighted_draw(rng, states, logweight)
    length(states) == length(logweight) ||
        throw(ArgumentError("states and logweight must have equal length"))
    isempty(states) && throw(ArgumentError("conditional must contain at least one state"))
    largest = maximum(logweight)
    isfinite(largest) ||
        throw(ArgumentError("conditional logweight must be finite or -Inf, with at least one finite value"))
    total = zero(float(largest))
    @inbounds for logweight in logweight
        total += exp(float(logweight) - float(largest))
    end
    r = rand(rng) * total
    cumulative = zero(total)
    @inbounds for i in 1:length(states)
        state = states[i]
        weight = exp(float(logweight[i]) - float(largest))
        cumulative += weight
        r < cumulative && return state
    end
    return first(state for (state, logweight) in zip(states, logweight) if logweight == largest)
end

reset!(sampler::GibbsSampler) = _reset!(sampler)

"""
    HeatBathConditional(logweight)

Construct a discrete Gibbs conditional from a linear log-weight. By default, the companion
adapters `local_state`, `local_alternatives`, and `delta_observable` provide candidate
information. A model can instead pass `current`, `alternatives`, and `change` callables, using
names and operations from its own API.
"""
struct HeatBathConditional{W,C,A,D}
    logweight::W
    current::C
    alternatives::A
    change::D
end

function HeatBathConditional(
    lw;
    current = local_state,
    alternatives = local_alternatives,
    change = (sys, obs, i, s_new) -> delta_observable(sys, obs, i, s_new),
)
    weight = _as_logweight(lw)
    assert_linear(weight, "heat bath")
    return HeatBathConditional(weight, current, alternatives, change)
end

@inline function (conditional::HeatBathConditional)(sys, i)
    lw = conditional.logweight
    alternatives = conditional.alternatives(sys, i)
    changes = map(s -> conditional.change(sys, Val(observable(lw)), i, s), alternatives)
    weights = map(Δ -> logweight(lw, Δ), changes)
    current_weight = isempty(weights) ? logweight(lw, 0) : zero(first(weights))
    return (states=(conditional.current(sys, i), alternatives...),
            logweight=(current_weight, weights...))
end

"""
    HeatBathSampler{E,RNG} <: AbstractSelectSampler

    HeatBathSampler(rng, ensemble)

A heat-bath (single-site Gibbs) sampler that draws the new local state directly from the exact
conditional via [`select!`](@ref). [`GibbsSampler`](@ref) with a [`HeatBathConditional`](@ref)
expresses the same thing in the general interface; this narrower form stays because it returns
`nothing` for a null move, letting the caller's inner loop skip the update, and is for now the
faster path. It is expected to retire once the general one matches it.

There is no accept/reject step and hence no `accepted` counter — which is why the select family
is a sibling of [`AbstractAcceptSampler`](@ref) rather than a subtype of it. For a two-state
update the conditional coincides with [`GlauberBalance`](@ref).
"""
mutable struct HeatBathSampler{E,RNG<:AbstractRNG} <: AbstractSelectSampler
    rng::RNG
    logweight::E
    steps::Int
end

function HeatBathSampler(rng::AbstractRNG, lw)
    assert_linear(lw, "heat bath")   # select!'s shift trick needs linearity
    return HeatBathSampler(rng, _as_logweight(lw), 0)
end

"""
    select!(sampler::HeatBathSampler, sys, i) -> s_new or nothing

Draw from the exact local conditional of site `i`, `p(s) ∝ exp(logweight(ensemble, E(s)))`.
The model-independent form accepts alternatives and their observable changes directly. Like
`accept!`, it only DECIDES: it returns the drawn state (or `nothing` for a null move) and the
caller applies it:

    s_new = select!(sampler, alternatives, changes)
    s_new === nothing || apply_model_change(sys, i, s_new)

One uniform draw per call, tower-sampled on the UNNORMALIZED weights: the current state
carries weight `exp(0) = 1` (energies are measured relative to it — a shift that cancels in
the conditional for LINEAR ensembles, gated at construction), alternative `s` carries
`exp(logweight(ens, ΔE_s))`; `r ~ U[0, 1 + Σw)` picks the segment. The weights are exactly
the self-normalized importance weights of the local states under the ensemble — the same
quantity `reweight` computes globally.

There is no accept/reject step, but the conditional may re-draw the current state (a null
move) — heat bath is *rejectionless*, not rejection-free. For the rejection-free
construction, where null moves are integrated into waiting times, see [`NFoldRates`](@ref).

Works on argument DIFFERENCES and therefore requires a linear log-weight (gated at
construction); the coordinate is whatever that log-weight names, not necessarily energy.
Planned extension: a variant taking an explicit list of conditional weights, for targets whose
weights do not derive from a local difference at all (e.g. grand-canonical insertion/deletion).
"""
function select!(sampler::HeatBathSampler, alternatives, changes)
    lw = logweight(sampler)
    sts = alternatives
    Δs = changes
    ws    = map(Δ -> exp(lw(Δ)), Δs)         # and its UNNORMALIZED conditional weight

    # Tower sampling over [current state, alternatives...]. The current state is not in `ws`:
    # it carries exp(0) = 1, so the normalization is 1 + Σw and is never formed explicitly.
    sampler.steps += 1
    r = rand(sampler.rng) * (1.0 + sum(ws))
    r <= 1.0 && return nothing               # the first segment is the current state: null move
    cumulated_weight = 1.0                   # cumulative UNNORMALIZED weight (tower sampling,
    for a in eachindex(sts)                  # cf. the cumulated_rates scan in next_event)
        cumulated_weight += ws[a]
        r < cumulated_weight && return sts[a]
    end
    return nothing
end

function select!(
    sampler::HeatBathSampler,
    sys,
    i::Int;
    alternatives = s -> local_alternatives(s, i),
    change = (s, obs, i, state) -> delta_observable(s, obs, i, state),
)
    states = alternatives(sys)
    changes = map(
        state -> change(sys, Val(observable(logweight(sampler))), i, state),
        states,
    )
    return select!(sampler, states, changes)
end
