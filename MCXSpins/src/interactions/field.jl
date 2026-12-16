# ── ExternalField: −Σ⟨h_i, σ_i⟩ with h in spin space ─────────────────────────
#
# Two kinds, and the TYPE OF h is what tells them apart — which is exactly the distinction
# between the two readings of "a vector of numbers":
#
#   UNIFORM         h is ONE element of spin space: a scalar, a phasor, or a StaticVector (an
#                   SVector is what a Heisenberg spin IS). Then h factors out of the sum, so
#                   the cache is Σσ (the magnetization) and h is applied in `energy`.
#   SITE-DEPENDENT  h is a plain AbstractVector, one entry per site (random-field models).
#                   Nothing factors out, so the cache is Σ⟨hᵢ,σᵢ⟩ and the parameter is −1.
#
# The kind is therefore not stored: it IS the type of h, read off by these two aliases. That
# way the two cannot disagree — there is no way to build a "uniform" field holding per-site
# data, which the cache would then be typed wrongly for.

"""
    ExternalField(h)

Field term −Σ_i ⟨h, σ_i⟩. The type of `h` **is** the kind: a scalar or a `StaticVector` — one
element of spin space, e.g. `SVector(0, 0, 1)` for a Heisenberg direction — gives a *uniform*
field, while a plain `AbstractVector`, one entry per site, gives a *site-dependent* one
(random-field models).

A uniform field couples to Σσ and is therefore named `:M`: supplying one replaces the
magnetization term a system would otherwise track for free. A site-dependent field caches
Σ⟨hᵢ,σᵢ⟩ instead and is named `:E_field`.
"""
struct ExternalField{H, TC} <: AbstractInteraction
    h::H
    cache::Cache{TC}
end

const UniformField = ExternalField{<:Union{Real, Complex, StaticVector}}
const PerSiteField = ExternalField{<:AbstractVector}

ExternalField(h::Real) = ExternalField(h, Cache(0))
ExternalField(h::Complex) = ExternalField(ComplexF64(h), Cache(zero(ComplexF64)))
# One element of spin space (a Heisenberg direction), NOT one entry per site: the cache is Σσ,
# typed like it.
ExternalField(h::StaticVector) = ExternalField(h, Cache(zero(h)))
ExternalField(h::AbstractVector) = ExternalField(h, Cache(_field_cache_zero(eltype(h))))

# A site-dependent field caches the SCALAR Σ⟨hᵢ,σᵢ⟩, so the cache type follows from the
# spin-space product — field entries live in spin space, so ⟨h,h⟩ has the same type as ⟨h,σ⟩.
# (Promoting with Int keeps Int8-like entries from accumulating in a narrow type.)
@inline _field_cache_zero(::Type{ET}) where {ET} =
    zero(promote_type(typeof(_dot(zero(ET), zero(ET))), Int))

@inline delta(t::UniformField, spins, i, s_new) = _spin_sum_delta(s_new, @inbounds spins[i])
@inline energy(t::UniformField, δ) = -_dot(δ, t.h)
@inline energy(t::UniformField) = -_dot(t.cache.val, t.h)
recompute!(t::UniformField, spins) = (t.cache.val = _spin_sum(spins); nothing)

@inline delta(t::PerSiteField, spins, i, s_new) =
    _dot(s_new - (@inbounds spins[i]), @inbounds t.h[i])
@inline energy(::PerSiteField, δ) = -δ
@inline energy(t::PerSiteField) = -t.cache.val
recompute!(t::PerSiteField, spins) =
    (t.cache.val = sum(i -> _dot(spins[i], t.h[i]), eachindex(spins)); nothing)

# Two-site change (Kawasaki).
@inline delta(t::UniformField, spins, ij::NTuple{2,Int}, s_new::NTuple{2}) =
    _spin_sum_delta(s_new[1], @inbounds spins[ij[1]]) + _spin_sum_delta(s_new[2], @inbounds spins[ij[2]])
@inline delta(t::PerSiteField, spins, ij::NTuple{2,Int}, s_new::NTuple{2}) =
    _dot(s_new[1] - (@inbounds spins[ij[1]]), @inbounds t.h[ij[1]]) +
    _dot(s_new[2] - (@inbounds spins[ij[2]]), @inbounds t.h[ij[2]])

# A uniform field caches Σσ -- the magnetization it couples to. A site-dependent field caches
# Σ⟨hᵢ,σᵢ⟩ instead, a different quantity with its own name.
observable(::UniformField) = :M
observable(::PerSiteField) = :E_field

# Shape agreement (checked once, at system construction).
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
