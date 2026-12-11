# ── General spin_flip! ───────────────────────────────────────────────────────
#
# One local update for any AbstractSpinSystem through the standard hooks (propose_state →
# delta_interactions → accept! → modify!). The model hands the sampler physical
# quantities, never a logweight: a linear ensemble (Boltzmann) takes the O(1) local ΔE
# (accept!(sampler, ΔE)); a nonlinear ensemble (multicanonical, Wang-Landau) takes the absolute
# energies around the move (accept!(sampler, E_old => E_new) — also drives visit recording). The
# sampler owns the target π; energy stays a package-level concept.
#
# The single-site update is the primitive: spin_flip!(sys, sampler, i) updates site i. The common
# Monte Carlo step spin_flip!(sys, sampler) is the thin wrapper that draws a uniform site with
# pick_site. Making the site explicit is what enables deterministic schemes — a typewriter
# sweep is just `for i in eachindex(sys.spins); spin_flip!(sys, sampler, i); end`.
#
# Discrete spins need no proposal parameter. A continuous spin takes a step width at the update
# call (kept there so it stays adaptable) through its OWN spin_flip! method — e.g. XY's rotation
# half-width: spin_flip!(sys, sampler; Δθ) or spin_flip!(sys, sampler, i; Δθ). The width is forwarded to
# that spin type's propose_state; a discrete propose_state simply takes no extra argument.

# What a single-site flip changes, by name. The system owns the caches; the move owns the
# delta rules, because only the move knows what it perturbs. The log-weight says which names it
# needs (`logweight_terms`, `obsname`, `islinear`), so nothing unasked-for is computed -- all resolved at
# compile time from the log-weight's type.
#
# `:arg` is MonteCarloX's unnamed default and means "the natural coordinate of this system",
# which for spins is the energy. That assumption lives here, in the model package where it is
# true, never in MonteCarloX.

@inline flip_value(sys, site, s_new, δs, ::Val{:E}) = energy(sys)
@inline flip_delta(sys, site, s_new, δs, ::Val{:E}) = energy(sys.interactions, δs)

@inline flip_value(sys, site, s_new, δs, ::Val{:arg}) = flip_value(sys, site, s_new, δs, Val(:E))
@inline flip_delta(sys, site, s_new, δs, ::Val{:arg}) = flip_delta(sys, site, s_new, δs, Val(:E))

# Anything an interaction term caches is an observable, reachable by its name: the delta is
# already in δs, the absolute value is the term's cache.
@inline function flip_delta(sys, site, s_new, δs, ::Val{name}) where {name}
    haskey(δs, name) || throw(ArgumentError(
        "a site flip has no rule for observable :$(name); it serves (:arg, :E, :M) and the " *
        "interaction terms $(keys(δs)). A move that CONSERVES an observable says so with a " *
        "zero delta, not by omitting it."))
    return δs[name]
end
@inline flip_value(sys, site, s_new, δs, ::Val{name}) where {name} =
    sys.interactions[name].cache.val

# One term's entry: the delta where that term is linear, the endpoints where it is not.
@inline function flip_entry(t, sys, site, s_new, δs)
    v = Val(obsname(t))
    Δ = flip_delta(sys, site, s_new, δs, v)
    islinear(t) && return Δ
    x = flip_value(sys, site, s_new, δs, v)
    return x => x + Δ
end

# Build exactly the deltas this log-weight declares, named by observable.
@inline flip_deltas(lw, sys, site, s_new, δs) =
    NamedTuple{observables(lw)}(map(t -> flip_entry(t, sys, site, s_new, δs), logweight_terms(lw)))

# Apply a proposed new state at `site` through the shared hooks (delta_interactions → accept → modify!).
@inline function _flip!(sys, sampler::AbstractAcceptSampler, site, s_new)
    δs = delta_interactions(sys, site, s_new)
    accepted = accept!(sampler, flip_deltas(logweight(sampler), sys, site, s_new, δs))
    accepted && modify!(sys, site, s_new, δs)
    return nothing
end

# Parameter-free proposal (discrete spins): site primitive + random-site wrapper.
@inline spin_flip!(sys::AbstractSpinSystem, sampler::AbstractAcceptSampler, site::Integer) =
    _flip!(sys, sampler, site, propose_state(sampler.rng, sys, site))
@inline spin_flip!(sys::AbstractSpinSystem, sampler::AbstractAcceptSampler) =
    spin_flip!(sys, sampler, pick_site(sampler.rng, length(sys.spins)))

# XY: the rotation half-width Δθ lives at the update call — same site-primitive/random-wrapper
# split, with Δθ forwarded to the XY propose_state.
@inline spin_flip!(sys::SpinSystem{<:Any, <:XYSpin}, sampler::AbstractAcceptSampler, site::Integer; Δθ::Real) =
    _flip!(sys, sampler, site, propose_state(sampler.rng, sys, site, Δθ))
@inline spin_flip!(sys::SpinSystem{<:Any, <:XYSpin}, sampler::AbstractAcceptSampler; Δθ::Real) =
    spin_flip!(sys, sampler, pick_site(sampler.rng, length(sys.spins)); Δθ)

# ── Heat bath ─────────────────────────────────────────────────────────────────
#
# The conditional itself is the core Gibbs primitive `select!` (generic over the site
# interface — no logweight in this package). Same site-primitive/random-wrapper split as
# above: the primitive decides, this update applies (raw-state modify!).

@inline function spin_flip!(sys::SpinSystem{<:Any, <:Spin}, sampler::AbstractSelectSampler, site::Integer)
    s_new = select!(sampler, sys, site)
    (s_new === nothing || s_new == sys.spins[site]) || modify!(sys, site, s_new)
    return nothing
end

@inline spin_flip!(sys::SpinSystem{<:Any, <:Spin}, sampler::AbstractSelectSampler) =
    spin_flip!(sys, sampler, pick_site(sampler.rng, length(sys.spins)))
