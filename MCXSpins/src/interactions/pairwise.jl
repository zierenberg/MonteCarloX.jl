"""
    PairInteraction(J, partners)

Pair term −J Σ_{<ij>}⟨s_i,s_j⟩ with one shared coupling, caching Σ_{<ij>}⟨s_i,s_j⟩.
`partners[i]` lists the sites interacting with site `i`; its container is a type parameter —
`Vector{NTuple{NN,Int}}` for fixed-degree lattices (fast path) or `Vector{Vector{Int}}` for
arbitrary graphs. Kept distinct from [`PairInteractionMatrix`](@ref), which for a uniform J
would lose both the exact Int cache (hence tabulated acceptance) and that fast path.
"""
struct PairInteraction{TJ<:Real, TN, TC} <: AbstractInteraction
    J::TJ
    partners::Vector{TN}
    cache::Base.RefValue{TC}
end
PairInteraction(J::Real, partners::Vector) = PairInteraction(J, partners, Ref(0))

@inline delta(t::PairInteraction, spins, i, s_new) =
    _dot(s_new - (@inbounds spins[i]), partner_sum(t.partners, spins, i))
@inline energy(t::PairInteraction, δ) = -t.J * δ
@inline energy(t::PairInteraction) = -t.J * t.cache[]

function recompute!(t::PairInteraction, spins)
    acc = zero(t.cache[])
    @inbounds for i in eachindex(spins)
        acc += _dot(spins[i], partner_sum(t.partners, spins, i))
    end
    t.cache[] = _half(acc)
    return nothing
end

partners(t::PairInteraction, i) = t.partners[i]
observable(::PairInteraction) = :E_pair

# Kawasaki: the cross-term corrects the i-j bond(s), which each partner sum sees from one end.
@inline function delta(t::PairInteraction, spins, ij::Tuple{Integer,Integer}, s_new::NTuple{2})
    i, j = ij
    @inbounds dsi = s_new[1] - spins[i]
    @inbounds dsj = s_new[2] - spins[j]
    δ = _dot(dsi, partner_sum(t.partners, spins, i)) +
        _dot(dsj, partner_sum(t.partners, spins, j))
    nbonds = 0
    @inbounds for k in t.partners[i]
        nbonds += Int(k == j)
    end
    return δ + nbonds * _dot(dsi, dsj)
end
