"""
    spin_exchange!(sys, sampler; topology=first(sys.interactions))

One Kawasaki move: swap the spins of a random site and one of its partners, scored through the
two-site delta family. `topology` selects the pair term whose partner table defines locality.
Proposing the unordered pair (i,j) either way round is symmetric even for varying degree, so
detailed balance holds; identity swaps are skipped without counting an attempt.

A swap moves energy but conserves Σσ, so `:M` reports a delta of exactly zero — a
multimagnetic target driven by exchanges alone never moves in M.
"""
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
    if accept!(sampler, move_coordinates(logweight(sampler), sys, δs))
        commit!(sys.interactions, δs)
        @inbounds spins[i] = sj
        @inbounds spins[j] = si
    end
    return nothing
end
