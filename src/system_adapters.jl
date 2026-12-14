# ── Site interface ───────────────────────────────────────────────────────────
# Optional adapter vocabulary for convenience implementations such as HeatBathSampler,
# HeatBathConditional, SiteEvents, and NFoldRates. Core sampler interfaces do not call it.
# Each specialized adapter also accepts callables so a model need not extend these names.

"""
    nsites(sys)

Optional site-count adapter used by `SiteEvents` when its default indexing is selected.
"""
function nsites end

"""
    local_state(sys, i)

Optional query used by `HeatBathConditional`'s default adapter.
"""
function local_state end

"""
    local_alternatives(sys, i)

Optional candidate adapter used by heat-bath and site-event convenience components.
"""
function local_alternatives end

"""
    partners(sys, i)

Optional dependency adapter used by `SiteEvents` to refresh invalidated rates.
"""
function partners end

"""
    delta_observable(sys, ::Val{name}, i, s_new)

Optional local-change adapter used by heat-bath and n-fold convenience components.
The adapter asks for whatever its
log-weight is defined over, so the sampled coordinate is never assumed to be energy: a
multimagnetic target asks for `:M`, a Boltzmann one for `:E`.

The change is zero when `s_new` is the current value. Rules that use local changes, including
the optional default adapters [`NFoldRates`](@ref) and [`HeatBathConditional`](@ref), require a
linear log-weight.
"""
function delta_observable end

"""
    modify!(sys, i, s_new)
    modify!(sys, event, t)

Optional adapter function for applying a selected local state at site `i`, or an `event` at time
`t`, to `sys`.

This is an optional adapter hook, not a universal system requirement. Core sampler methods
return decisions, candidates, or events and do not call it. Specialized event generators may
use it by default, but accept an `apply!` callback so the model need not extend this name.
"""
function modify! end
