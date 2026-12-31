"""
    VisionConeInteraction(κ, dims::NTuple)

Nonreciprocal cone term (Garcés–Levis): every spin couples with an extra `κ` to the neighbors
inside its vision cone — the +axis neighbors for an up spin, the −axis ones for a down spin.
Carries only that extra; compose with a `PairInteraction` for the reciprocal coupling (see
[`VisionConeIsingSystem`](@ref)). Asymmetric (i may see j while j looks away), so there is no
Hamiltonian and no cache, and `energy(t, δ)` is the local rule with the cone frozen.
"""
struct VisionConeInteraction{D} <: AbstractInteraction
    κ::Float64
    partners_pos::Vector{NTuple{D,Int}}
    partners_neg::Vector{NTuple{D,Int}}
end
function VisionConeInteraction(κ::Real, dims::NTuple{D,<:Integer}) where D
    pos, neg = oriented_partners(Int.(dims))
    return VisionConeInteraction(Float64(κ), pos, neg)
end

symmetry(::VisionConeInteraction) = AsymmetricCoupling()

@inline function delta(t::VisionConeInteraction, spins, i, s_new::Int8)
    @inbounds s_old = Int(spins[i])
    fwd = s_old > 0 ? partner_sum(t.partners_pos, spins, i) :
          (s_old < 0 ? partner_sum(t.partners_neg, spins, i) : 0)
    return -(Int(s_new) - s_old) * t.κ * fwd
end
@inline energy(::VisionConeInteraction, δ) = δ
@inline commit!(::VisionConeInteraction, δ) = nothing
recompute!(::VisionConeInteraction, spins) = nothing
energy(::VisionConeInteraction) = error("vision-cone coupling: no Hamiltonian, cache-free")

partners(t::VisionConeInteraction, i) = (t.partners_pos[i]..., t.partners_neg[i]...)
observable(::VisionConeInteraction) = :E_cone

delta(::VisionConeInteraction, spins, ::Tuple{Integer,Integer}, ::NTuple{2}) =
    error("two-site exchange: not defined for the vision-cone dynamics")
