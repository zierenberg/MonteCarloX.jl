"""
    spin_flip!(sys, sampler[, site]; Δθ)

One single-spin update: propose a new state at `site` (uniformly drawn if omitted), score it
through the sampler's ensemble and balance, and commit it on acceptance. The site-taking form
is the primitive, so a typewriter sweep is
`for i in eachindex(sys.spins); spin_flip!(sys, sampler, i); end`.

Continuous spin types take their step width here, so it stays adaptable per call (for XY, the
rotation half-width `Δθ`). Given an `AbstractSelectSampler` such as [`HeatBathSampler`](@ref)
the new state is drawn from the local conditional and no acceptance step is needed.
"""
function spin_flip! end

@inline function _flip!(sys, sampler::AbstractAcceptSampler, site, s_new)
    δs = delta_interactions(sys, site, s_new)
    accept!(sampler, move_coordinates(logweight(sampler), sys, δs)) &&
        modify!(sys, site, s_new, δs)
    return nothing
end

@inline spin_flip!(sys::AbstractSpinSystem, sampler::AbstractAcceptSampler, site::Integer) =
    _flip!(sys, sampler, site, propose_state(sampler.rng, sys, site))
@inline spin_flip!(sys::AbstractSpinSystem, sampler::AbstractAcceptSampler) =
    spin_flip!(sys, sampler, pick_site(sampler.rng, length(sys.spins)))

@inline spin_flip!(sys::SpinSystem{<:Any, <:XYSpin}, sampler::AbstractAcceptSampler, site::Integer; Δθ::Real) =
    _flip!(sys, sampler, site, propose_state(sampler.rng, sys, site, Δθ))
@inline spin_flip!(sys::SpinSystem{<:Any, <:XYSpin}, sampler::AbstractAcceptSampler; Δθ::Real) =
    spin_flip!(sys, sampler, pick_site(sampler.rng, length(sys.spins)); Δθ)

"""
    HeatBathConditional(logweight)

The local conditional of a discrete [`SpinSystem`](@ref): the log-weights of **every** state of
a site, its current one included, whose change is zero. Linear log-weights only, since the
conditional is formed from differences.
"""
struct HeatBathConditional{LW}
    logweight::LW

    # Inner, not outer: an outer one would overwrite the struct's default constructor, and a
    # method overwrite is fatal during precompilation.
    function HeatBathConditional(lw)
        weight = MonteCarloX._as_logweight(lw)
        assert_linear(weight, "heat bath")
        return new{typeof(weight)}(weight)
    end
end

@inline function (conditional::HeatBathConditional)(sys::SpinSystem{<:Any, <:Spin}, i)
    obs = Val(observable(conditional.logweight))
    changes = map(s -> delta_observable(sys, obs, i, s), states(sys.spintype))
    return heat_bath_logweights(conditional.logweight, changes)
end

"""
    HeatBathSampler(rng, logweight)

Single-site heat bath: a `GibbsSampler` over a [`HeatBathConditional`](@ref). `select!` returns
an index into `states(sys.spintype)`, which `spin_flip!` maps back to a spin value.
"""
HeatBathSampler(rng::AbstractRNG, lw) = GibbsSampler(rng, HeatBathConditional(lw))

@inline function spin_flip!(sys::SpinSystem{<:Any, <:Spin}, sampler::AbstractSelectSampler, site::Integer)
    s_new = @inbounds states(sys.spintype)[select!(sampler, sys, site)]
    s_new == @inbounds(sys.spins[site]) || modify!(sys, site, s_new)
    return nothing
end

@inline spin_flip!(sys::SpinSystem{<:Any, <:Spin}, sampler::AbstractSelectSampler) =
    spin_flip!(sys, sampler, pick_site(sampler.rng, length(sys.spins)))
