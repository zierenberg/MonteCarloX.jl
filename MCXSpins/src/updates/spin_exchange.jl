# ── Kawasaki spin exchange ────────────────────────────────────────────────────
#
# Two-site update through the two-site delta method family (interactions.jl): the change
# record for setting the spins of (i, j) simultaneously. A spin EXCHANGE conserves Σσ
# Kawasaki dynamics: the order parameter is conserved.

"""
    spin_exchange!(sys, sampler; topology=first(sys.interactions))

One Kawasaki move: swap the spins of a random site and one of its partners, accepted via the
two-site delta family through the sampler's ensemble and balance. `topology` selects the
pair term whose partner table defines locality. Proposing the unordered pair (i,j) as
i-then-j or j-then-i is symmetric even for varying degree, so detailed balance holds.
Identity swaps (equal spins) are skipped without counting an attempt.
"""
# A spin exchange moves energy but CONSERVES magnetization: swapping two spins leaves Σσ
# untouched, so :M reports a zero delta. That is a statement about this move, not an omission --
# a multimagnetic target driven by exchanges alone simply never moves in M.

@inline exchange_value(sys, δs, ::Val{:E}) = energy(sys)
@inline exchange_delta(sys, δs, ::Val{:E}) = energy(sys.interactions, δs)
@inline exchange_value(sys, δs, ::Val{:M}) = magnetization(sys)
@inline exchange_delta(sys, δs, ::Val{:M}) = zero(magnetization(sys))
@inline exchange_value(sys, δs, ::Val{:arg}) = exchange_value(sys, δs, Val(:E))
@inline exchange_delta(sys, δs, ::Val{:arg}) = exchange_delta(sys, δs, Val(:E))

@inline exchange_delta(sys, δs, ::Val{name}) where {name} = throw(ArgumentError(
    "a spin exchange has no rule for observable :$(name); it serves (:arg, :E, :M)"))
@inline exchange_value(sys, δs, v::Val) = exchange_delta(sys, δs, v)

@inline function exchange_entry(t, sys, δs)
    v = Val(obsname(t))
    Δ = exchange_delta(sys, δs, v)
    islinear(t) && return Δ
    x = exchange_value(sys, δs, v)
    return x => x + Δ
end
@inline exchange_deltas(lw, sys, δs) =
    NamedTuple{observables(lw)}(map(t -> exchange_entry(t, sys, δs), logweight_terms(lw)))

@inline function spin_exchange!(sys::SpinSystem, sampler::AbstractAcceptSampler;
                                topology::PairInteraction=first(sys.interactions))
    spins = sys.spins
    i = pick_site(sampler.rng, length(spins))
    nb = @inbounds topology.partners[i]
    j = @inbounds nb[rand(sampler.rng, 1:length(nb))]
    @inbounds si = spins[i]
    @inbounds sj = spins[j]
    si == sj && return nothing
    δs = delta(sys.interactions, spins, (i, j), (sj, si))
    if accept!(sampler, exchange_deltas(logweight(sampler), sys, δs))
        commit!(sys.interactions, δs)
        @inbounds spins[i] = sj
        @inbounds spins[j] = si
    end
    return nothing
end
