"""
    AbstractSpinSystem <: AbstractSystem

Base type for spin systems. The update functions drive any subtype through the hooks

    propose_state(rng, sys, i, params...) -> new spin state (continuous spins take a trailing
                                           step width, e.g. the XY rotation half-width Δθ)
    delta_interactions(sys, i, s_new)   -> δs: what the move would change, one delta per
                                           interaction term (defaults to `nothing`)

    modify!(sys, i, s_new, δs)          -> write the new state and add those deltas to the
                                           term caches
    modify!(sys, i, s_new)              -> the same commit for a caller holding no δs: it
                                           computes one and forwards to the form above

`δs` is the move's bookkeeping, computed once and used twice: the update reads from it the
numbers that score the move (what `accept!` is given), and on acceptance hands the same `δs`
to `modify!`, which commits it. No interaction term is evaluated twice per step.

There is one modify path, with two entry points. The four-argument form is for callers that
already hold `δs` — the accept/reject updates, which needed it to score the move anyway. The
three-argument form is what MonteCarloX itself calls (heat bath, n-fold way, tests): core
decides a move from the site interface alone and cannot speak of interaction terms, so it
names only the new state and lets the system work out the deltas.
"""
abstract type AbstractSpinSystem <: AbstractSystem end

"""
    delta_interactions(sys, i, s_new)

Per-term deltas (`δs`) for setting site `i` to `s_new`, system specific. Default: `nothing`
(the fallback hooks below then route to the raw-state methods).
"""
@inline delta_interactions(sys::AbstractSpinSystem, i, s_new) = nothing


@inline MonteCarloX.modify!(sys::AbstractSpinSystem, i, s_new, ::Nothing) = modify!(sys, i, s_new)

"""
    pick_site(rng, N)

Randomly pick a site index from 1 to N.
"""
@inline pick_site(rng, N) = Int(rand(rng, UInt) % UInt(N)) + 1
