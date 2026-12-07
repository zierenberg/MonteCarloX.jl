"""
    AbstractSelectAlgorithm <: AbstractMarkovChainMonteCarlo

Driver family whose primitive is **candidate selection**: rather than judging one proposal, the
sampler is handed the weights of every candidate and returns the one that is taken. There is
nothing to refuse, hence no `accepted` counter — which is why this is a sibling of
[`AbstractAcceptAlgorithm`](@ref) rather than a subtype of it.

[`HeatBathAlgorithm`](@ref) selects from the exact local conditional; Suwa-Todo belongs here and
needs no new type; [`AbstractKineticMonteCarlo`](@ref) is the same selection plus a waiting time.

The contract is `steps` and a [`select!`](@ref) method. A target is optional: Gillespie's rates
are the model, so it carries no `logweight`.
"""
abstract type AbstractSelectAlgorithm <: AbstractMarkovChainMonteCarlo end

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
— the Gibbs / heat-bath primitive, generic over the site interface (`local_states`,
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
    sts   = local_states(sys, i)             # the alternatives to the current state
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
