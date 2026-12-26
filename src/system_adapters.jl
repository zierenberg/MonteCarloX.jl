#### Site interface ####
#
# A shared vocabulary for model packages: what a convenience component asks a system about one
# site. MonteCarloX calls none of it -- `HeatBathConditional`, `SiteEvents` and `NFoldRates` live
# in MCXSpins, and each also accepts a callable, so extending these names is optional.

"""
    nsites(sys)

Number of sites, for a component's default site indexing.
"""
function nsites end

"""
    local_state(sys, i)

Current state of site `i`.
"""
function local_state end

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

Apply state `s_new` at site `i`, the companion of [`local_alternatives`](@ref). The kinetic loop
does not use it: [`advance!`](@ref) takes the model's own event-application function as its
`modify!` callback, whatever that is named.
"""
function modify! end
