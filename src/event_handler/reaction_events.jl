# ── ReactionEvents: the reaction-network event generator ──────────────────────
#
# Second member of the generator family (see site_events.jl): events are the REACTION
# CHANNELS of a well-mixed network — association, dissociation, birth, decay, … — with
# state-dependent propensities from a rate rule. The classic Gillespie SSA setting.
#
# Networks have few channels, so after each event ALL propensities are refreshed (O(R) per
# event). A species→reaction dependency graph, refreshing only the channels that share
# species with the fired one, is the natural optimization if large networks ever appear.
#
# A model can use the optional default adapter:
#
#     nreactions(sys)          — number of reaction channels
#     modify!(sys, r, t)       — fire channel r (update the species counts)
#
# or pass `n_reactions` and `apply!` directly. The rate rule is any callable
# `(sys, r) -> propensity`, e.g. mass action written out.

"""
    nreactions(sys)

Optional default adapter for the number of reaction channels used by [`ReactionEvents`](@ref).
Models may pass `n_reactions` directly instead.
"""
function nreactions end

"""
    ReactionEvents(sys, rates; n_reactions, apply!)

Event generator over the reaction channels of `sys`: events are channel indices `1:R` with
propensities `rates(sys, r)` — mass action written as a plain callable. Feed to the KMC
loop like any event source:

    src = ReactionEvents(sys, (s, r) -> r == 1 ? s.k_on * s.A * s.B : s.k_off * s.AB)
    advance!(KineticSampler(rng), src, total_time; modify! = modify!, observe!)

The generator maintains its propensities itself. By default it uses the optional `nreactions`
and `modify!` adapter names; `n_reactions` and `apply!` let a model use its own API. If you
modify `sys` outside the loop, reconstruct the generator (O(R)).

Note: This is still completely experimental
"""
struct ReactionEvents{S,R,F} <: AbstractEventHandlerRate{Int}
    sys::S
    rates::R
    tree::EventRateTree
    apply!::F
end

function ReactionEvents(
    sys,
    rates;
    n_reactions::Integer = nreactions(sys),
    apply! = modify!,
)
    re = ReactionEvents{typeof(sys),typeof(rates),typeof(apply!)}(
        sys, rates, EventRateTree(n_reactions), apply!)
    _refresh_reactions!(re)
    @warn "ReactionEvents is still experimental; the API may change."
    return re
end

function _refresh_reactions!(re::ReactionEvents)
    for r in 1:length(re.tree)
        re.tree[r] = re.rates(re.sys, r)
    end
    return nothing
end

Base.length(re::ReactionEvents) = length(re.tree)
total_rate(re::ReactionEvents) = total_rate(re.tree)
next_event(rng::AbstractRNG, re::ReactionEvents) = next_event(rng, re.tree)

# Fire the drawn channel on the system and re-evaluate the propensities.
function modify!(re::ReactionEvents, event::Int, t)
    re.apply!(re.sys, event, t)
    _refresh_reactions!(re)
    return nothing
end
