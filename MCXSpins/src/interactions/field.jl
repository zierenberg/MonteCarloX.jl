"""
    ExternalField(h)

Field term −Σ_i ⟨h, σ_i⟩. The type of `h` **is** the kind, so the two cannot disagree:

  - *uniform* — `h` is one element of spin space (a scalar, a phasor, or a `StaticVector` such
    as `SVector(0, 0, 1)`). It factors out of the sum, so the cache is Σσ and the term is named
    `:M`: supplying one replaces the magnetization term a system tracks by default.
  - *site-dependent* — `h` is a plain `AbstractVector`, one entry per site (random-field
    models). Nothing factors out, so the cache is Σ⟨hᵢ,σᵢ⟩ and the term is named `:E_field`.
"""
struct ExternalField{H, TC} <: AbstractInteraction
    h::H
    cache::Base.RefValue{TC}
end

const UniformField = ExternalField{<:Union{Real, Complex, StaticVector}}
const PerSiteField = ExternalField{<:AbstractVector}

ExternalField(h::Real) = ExternalField(h, Ref(0))
ExternalField(h::Complex) = ExternalField(ComplexF64(h), Ref(zero(ComplexF64)))
ExternalField(h::StaticVector) = ExternalField(h, Ref(zero(h)))
ExternalField(h::AbstractVector) = ExternalField(h, Ref(_field_cache_zero(eltype(h))))

# Entries live in spin space, so ⟨h,h⟩ types like ⟨h,σ⟩; the Int promotion widens Int8 entries.
@inline _field_cache_zero(::Type{ET}) where {ET} =
    zero(promote_type(typeof(_dot(zero(ET), zero(ET))), Int))

@inline delta(t::UniformField, spins, i, s_new) = _spin_sum_delta(s_new, @inbounds spins[i])
@inline energy(t::UniformField, δ) = -_dot(δ, t.h)
@inline energy(t::UniformField) = -_dot(t.cache[], t.h)
recompute!(t::UniformField, spins) = (t.cache[] = sum(spins); nothing)
observable(::UniformField) = :M

@inline delta(t::PerSiteField, spins, i, s_new) =
    _dot(s_new - (@inbounds spins[i]), @inbounds t.h[i])
@inline energy(::PerSiteField, δ) = -δ
@inline energy(t::PerSiteField) = -t.cache[]
recompute!(t::PerSiteField, spins) =
    (t.cache[] = sum(i -> _dot(spins[i], t.h[i]), eachindex(spins)); nothing)
observable(::PerSiteField) = :E_field

@inline delta(t::UniformField, spins, ij::Tuple{Integer,Integer}, s_new::NTuple{2}) =
    _spin_sum_delta(s_new[1], @inbounds spins[ij[1]]) + _spin_sum_delta(s_new[2], @inbounds spins[ij[2]])
@inline delta(t::PerSiteField, spins, ij::Tuple{Integer,Integer}, s_new::NTuple{2}) =
    _dot(s_new[1] - (@inbounds spins[ij[1]]), @inbounds t.h[ij[1]]) +
    _dot(s_new[2] - (@inbounds spins[ij[2]]), @inbounds t.h[ij[2]])

function check_shape(t::UniformField, spintype, N)
    _in_spin_space(spintype, t.h) || throw(ArgumentError(
        "a uniform field must live in spin space: got h::$(typeof(t.h)) for spins of type " *
        "$(typeof(one_state(spintype)))."))
    return nothing
end

function check_shape(t::PerSiteField, spintype, N)
    length(t.h) == N || throw(ArgumentError(
        "a site-dependent field needs one h per site: got $(length(t.h)) entries for $N sites. " *
        "A single element of SPIN SPACE is the uniform kind — write ExternalField(SVector(…))."))
    _in_spin_space(spintype, first(t.h)) || throw(ArgumentError(
        "field entries must live in spin space: got eltype $(eltype(t.h)) for spins of type " *
        "$(typeof(one_state(spintype)))."))
    return nothing
end
