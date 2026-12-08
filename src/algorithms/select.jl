"""
    AbstractSelectAlgorithm <: AbstractMarkovChainMonteCarlo

Driver family whose primitive is **candidate selection**: rather than judging one proposal, the
sampler is handed the weights of every candidate and returns the one that is taken. There is
nothing to refuse, hence no `accepted` counter — which is why this is a sibling of
[`AbstractAcceptAlgorithm`](@ref) rather than a subtype of it.

[`GibbsAlgorithm`](@ref) selects from user-provided conditionals; [`HeatBathAlgorithm`](@ref)
constructs a discrete conditional from local observable changes. [`AbstractKineticMonteCarlo`](@ref)
adds a waiting time to event selection.

The contract is `steps` and a [`select!`](@ref) method. A target is optional: Gillespie's rates
are the model, so it carries no `logweight`.
"""
abstract type AbstractSelectAlgorithm <: AbstractMarkovChainMonteCarlo end

"""
    GibbsAlgorithm(rng, conditional)

Draw a coordinate or block from a user-provided conditional. `conditional(state, i)` returns
either an object sampleable with `rand(rng, distribution)`, or a named tuple
`(states = ..., logweights = ...)`. In the latter form, states and log-weights are
nonempty tuples or vectors of equal length. All states must have the same concrete type,
as must all log-weights. Vectors must have concrete element types. Log-weights must be
finite or `-Inf`, with at least one finite value; a common additive offset does not affect
selection probabilities.

The provider is responsible for returning the conditional of the intended joint target.
The algorithm does not own or modify the state.
"""
mutable struct GibbsAlgorithm{RNG<:AbstractRNG,C} <: AbstractSelectAlgorithm
    rng::RNG
    conditional::C
    steps::Int
end

GibbsAlgorithm(rng::AbstractRNG, conditional) = GibbsAlgorithm(rng, conditional, 0)

"""
    select!(alg::GibbsAlgorithm, state, i)

Draw from `alg.conditional(state, i)`, count one update, and return the selected value.
The caller applies it, including when it equals the current value.
"""
function select!(alg::GibbsAlgorithm, state, i)
    selected = _conditional_draw(alg.rng, alg.conditional(state, i))
    alg.steps += 1
    return selected
end

@inline _conditional_draw(rng, distribution) = rand(rng, distribution)

@inline _conditional_draw(rng, result::NamedTuple{(:states, :logweights)}) =
    _weighted_draw(rng, result.states, result.logweights)

@inline function _weighted_draw(rng, states::NTuple{2,S},
                                logweights::NTuple{2,W}) where {S,W<:Real}
    lw1, lw2 = logweights
    isfinite(max(lw1, lw2)) ||
        throw(ArgumentError("conditional logweights must be finite or -Inf, with at least one finite value"))
    difference = lw2 - lw1 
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

function _weighted_draw(rng, states, logweights)
    length(states) == length(logweights) ||
        throw(ArgumentError("states and logweights must have equal length"))
    isempty(states) && throw(ArgumentError("conditional must contain at least one state"))
    largest = maximum(logweights)
    isfinite(largest) ||
        throw(ArgumentError("conditional logweights must be finite or -Inf, with at least one finite value"))
    weights = map(w -> exp(float(w) - float(largest)), logweights)
    total = sum(weights)
    r = rand(rng) * total
    cumulative = zero(total)
    for (state, weight) in zip(states, weights)
        cumulative += weight
        r < cumulative && return state
    end
    return first(state for (state, logweight) in zip(states, logweights) if logweight == largest)
end

reset!(alg::GibbsAlgorithm) = _reset!(alg)

"""
    HeatBathConditional(logweight)

Construct a discrete Gibbs conditional from a linear log-weight and the local-state protocol.
`local_state(sys, i)` supplies the current value, `local_alternatives(sys, i)` the other
candidates, and `delta_observable` their changes in the log-weight's observable.
The current value has log-weight zero; the common offset does not affect probabilities.
"""
struct HeatBathConditional{W}
    logweight::W
    function HeatBathConditional(lw)
        weight = _as_logweight(lw)
        assert_linear(weight, "heat bath")
        return new{typeof(weight)}(weight)
    end
end

@inline function (conditional::HeatBathConditional)(sys, i)
    lw = conditional.logweight
    alternatives = local_alternatives(sys, i)
    changes = map(s -> delta_observable(sys, Val(obsname(lw)), i, s), alternatives)
    weights = map(Δ -> logweight(lw, Δ), changes)
    current_weight = isempty(weights) ? logweight(lw, 0) : zero(first(weights))
    return (states=(local_state(sys, i), alternatives...),
            logweights=(current_weight, weights...))
end

"""
    HeatBathAlgorithm{E,RNG} <: AbstractSelectAlgorithm

    HeatBathAlgorithm(rng, ensemble)

The shipped member of the [`AbstractSelectAlgorithm`](@ref) family: a heat-bath (single-site
Gibbs) sampler that draws the new local state directly from the exact conditional via
[`select!`](@ref). There is no accept/reject step and hence no `accepted` counter — which is
why the select family is a sibling of [`AbstractAcceptAlgorithm`](@ref) rather than a subtype
of it. For a two-state update the conditional coincides with [`GlauberBalance`](@ref).
"""
mutable struct HeatBathAlgorithm{E,RNG<:AbstractRNG} <: AbstractSelectAlgorithm
    rng::RNG
    logweight::E
    steps::Int
end

function HeatBathAlgorithm(rng::AbstractRNG, lw)
    assert_linear(lw, "heat bath")   # select!'s shift trick needs linearity
    return HeatBathAlgorithm(rng, _as_logweight(lw), 0)
end

"""
    select!(alg::HeatBathAlgorithm, sys, i) -> s_new or nothing

Draw from the exact local conditional of site `i`, `p(s) ∝ exp(logweight(ensemble, E(s)))`
— the Gibbs / heat-bath primitive, generic over the site interface (`local_alternatives`,
`delta_observable`). Like `accept!`, it only DECIDES: it returns the drawn state (or `nothing`
for a null move — the conditional re-drew the current state) and the caller's update
template applies it, e.g.

    s_new = select!(alg, sys, i)
    s_new === nothing || modify!(sys, i, s_new)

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
function select!(alg::HeatBathAlgorithm, sys, i::Int)
    lw    = logweight(alg)
    coord = Val(obsname(lw))                 # the coordinate this target is over
    sts   = local_alternatives(sys, i)       # the alternatives to the current state
    Δs    = map(s -> delta_observable(sys, coord, i, s), sts)   # what each one would change
    ws    = map(Δ -> exp(lw(Δ)), Δs)         # and its UNNORMALIZED conditional weight

    # Tower sampling over [current state, alternatives...]. The current state is not in `ws`:
    # it carries exp(0) = 1, so the normalization is 1 + Σw and is never formed explicitly.
    alg.steps += 1
    r = rand(alg.rng) * (1.0 + sum(ws))
    r <= 1.0 && return nothing               # the first segment is the current state: null move
    cumulated_weight = 1.0                   # cumulative UNNORMALIZED weight (tower sampling,
    for a in eachindex(sts)                  # cf. the cumulated_rates scan in next_event)
        cumulated_weight += ws[a]
        r < cumulated_weight && return sts[a]
    end
    return nothing
end
