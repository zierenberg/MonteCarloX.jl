"""
    CrystalField(Δ)

Crystal-field term +Δ Σ_i σ_i² (discrete spins), caching Σσ².
"""
struct CrystalField{TΔ<:Real} <: AbstractInteraction
    Δ::TΔ
    cache::Base.RefValue{Int}
end
CrystalField(Δ::Real) = CrystalField(Δ, Ref(0))

@inline delta(t::CrystalField, spins, i, s_new::Int8) =
    Int(s_new)^2 - Int(@inbounds spins[i])^2
@inline energy(t::CrystalField, δ) = t.Δ * δ
@inline energy(t::CrystalField) = t.Δ * t.cache[]

recompute!(t::CrystalField, spins) = (t.cache[] = sum(s -> Int(s)^2, spins); nothing)

observable(::CrystalField) = :M2

@inline delta(t::CrystalField, spins, ij::Tuple{Integer,Integer}, s_new::NTuple{2,Int8}) =
    (Int(s_new[1])^2 - Int(@inbounds spins[ij[1]])^2) +
    (Int(s_new[2])^2 - Int(@inbounds spins[ij[2]])^2)
