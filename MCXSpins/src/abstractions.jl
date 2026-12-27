"""
    AbstractSpinSystem

Base type for spin systems. The update functions drive any subtype through three hooks:

    propose_state(rng, sys, i, params...)   new spin state
    delta_interactions(sys, i, s_new)       δs: one delta per interaction term
    modify!(sys, i, s_new, δs)              write the new state and commit those deltas

`δs` is computed once and used twice: the update reads from it the numbers that score the move
and, on acceptance, hands the same `δs` to `modify!`, so no term is evaluated twice per step.
`modify!(sys, i, s_new)` is the same commit for a caller holding no `δs` (heat bath, n-fold).
"""
abstract type AbstractSpinSystem end

"""
    local_alternatives(sys, i)

The states site `i` may take, for a component's default candidate set.
"""
function local_alternatives end

"""
    partners(sys, i)

The sites whose rates an event at `i` invalidates.
"""
function partners end

"""
    delta_observable(sys, ::Val{name}, i, s_new)

Change in observable `name` if site `i` took state `s_new`, and zero when it already holds it.
Asked per observable, so the sampled coordinate is never assumed to be energy: a multimagnetic
target asks for `:M`, a Boltzmann one for `:E`. Rules formed from such differences -- heat-bath
conditionals and n-fold rates alike -- need a linear log-weight.
"""
function delta_observable end

"""
    modify!(sys, i, s_new)

Apply state `s_new` at site `i`, the companion of [`local_alternatives`](@ref).
"""
function modify! end

"""
    delta_interactions(sys, i, s_new)

Per-term deltas for setting site `i` to `s_new`, system specific. Default `nothing`, which
routes `modify!` to the raw-state method.
"""
@inline delta_interactions(sys::AbstractSpinSystem, i, s_new) = nothing

@inline modify!(sys::AbstractSpinSystem, i, s_new, ::Nothing) = modify!(sys, i, s_new)

"""
    pick_site(rng, N)

Uniformly draw a site index from `1:N`.
"""
@inline pick_site(rng, N) = Int(rand(rng, UInt) % UInt(N)) + 1
