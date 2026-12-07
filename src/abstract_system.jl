"""
    AbstractSystem

Base type for all systems in MonteCarloX.
"""
abstract type AbstractSystem end

"""
    init!(sys::AbstractSystem, type::Symbol; kwargs...)
    init!(sys::AbstractSystem, state)

Initialize the state of a system, either from a named scheme (`:random`, `:up`, …) or from an
explicit configuration where the system supports one. Concrete methods are provided by
companion packages (MCXSpins, MCXSoftMatter, MCXLatticeMatter).
"""
function init! end

# ── Site interface ───────────────────────────────────────────────────────────
# The contract a model implements to drive local-transition dynamics: SiteEvents /
# NFoldRates (n-fold way, contact processes) and HeatBath. Concrete methods are
# provided by companion packages; NFoldRates and HeatBath additionally need
# `delta_observable`, and applying a move goes through `modify!(sys, i, s_new)`.

"""
    nsites(sys)

Number of sites of `sys`.
"""
function nsites end

"""
    local_states(sys, i)

Tuple of alternative states available at site `i` (the events `(i, s)` iterate over these).
"""
function local_states end

"""
    partners(sys, i)

Sites whose rates are invalidated when site `i` changes (its interaction neighbours).
"""
function partners end

"""
    delta_observable(sys, ::Val{name}, i, s_new)

Change of the observable `name` if site `i` takes `s_new`. The algorithm asks for whatever its
log-weight is defined over, so the sampled coordinate is never assumed to be energy: a
multimagnetic target asks for `:M`, a Boltzmann one for `:E`.

Needed by the rules that read a weight from a local change -- [`NFoldRates`](@ref) and
[`HeatBathAlgorithm`](@ref), both of which require a linear log-weight and so need only the
difference, never the absolute value.
"""
function delta_observable end

"""
    modify!(sys, i, s_new)
    modify!(sys, event, t)

Apply a decided change to `sys`: a new local state at site `i` (what the select family's updates
commit after [`select!`](@ref)), or an `event` at time `t` in continuous time. Defaults to a
no-op, so an event-driven system may keep its state in the event source instead.
"""
modify!(sys, event, t) = nothing
