"""
    SpinType

Kind of spin: the local value set, its storage type, and the single-spin proposal. Required
interface:

    one_state(spintype)                    reference "all up" state
    rand(rng, spintype)                    uniform draw from the local states
    propose_state(rng, spintype, s_old)    Monte Carlo proposal from the current state

Continuous spin types take a trailing step width on `propose_state`; discrete ones also
provide [`states`](@ref).
"""
abstract type SpinType end

"""
    Spin(S)

Discrete spin-`S` type in the integer σ-convention (σ = m·denominator(S), m = −S…S):
`Spin(1//2)` ↦ {−1,+1}, `Spin(1)` ↦ {−1,0,+1}, `Spin(3//2)` ↦ {−3,−1,+1,+3}. `S` is a type
parameter, so state lists are compile-time tuples.
"""
struct Spin{S} <: SpinType end
function Spin(s::Real)
    isinteger(2s) && s > 0 || throw(ArgumentError(
        "Spin(S) requires a positive integer or half-integer S (got S = $s): " *
        "the ladder m = -S…S in unit steps has 2S+1 states only for integer 2S"))
    return Spin{Rational{Int}(s)}()
end

"""
    states(spintype)

All local states of a discrete spin type, as a compile-time tuple in ascending σ order.
"""
@inline states(::Spin{S}) where S =
    ntuple(k -> Int8((2 * (k - 1) - Int(2S)) * denominator(S) ÷ 2), Val(Int(2S + 1)))

one_state(spintype::Spin) = states(spintype)[end]

function Base.rand(rng::AbstractRNG, spintype::Spin)
    sts = states(spintype)
    return sts[rand(rng, 1:length(sts))]
end

# One rand for a uniform draw among the 2S others: take a slot from 1:n-1, map a collision
# with s_old to slot n.
@inline function propose_state(rng::AbstractRNG, spintype::Spin, s_old::Int8)
    sts = states(spintype)
    n = length(sts)
    @inbounds s = sts[rand(rng, 1:n-1)]
    return s == s_old ? (@inbounds sts[n]) : s
end

# Kept separate: the generic path still draws rand(1:1), measurable in the tight Ising loop.
@inline propose_state(::AbstractRNG, ::Spin{1//2}, s_old::Int8) = Int8(-s_old)

"""
    XYSpin()

Planar-rotor spins: unit phasors (`ComplexF64`). The rotation half-width comes from the update
call, `spin_flip!(sys, sampler; Δθ)`, so step size stays adaptable per call.
"""
struct XYSpin <: SpinType end
one_state(::XYSpin) = 1.0 + 0.0im
Base.rand(rng::AbstractRNG, ::XYSpin) = cis(2π * rand(rng))

@inline propose_state(rng::AbstractRNG, ::XYSpin, s_old::ComplexF64, Δθ::Real) =
    cis(angle(s_old) + Δθ * (2 * rand(rng) - 1))

"""
    HeisenbergSpin()

Classical Heisenberg spins: unit 3-vectors (`SVector{3,Float64}`), proposed uniformly on the
sphere.
"""
struct HeisenbergSpin <: SpinType end
one_state(::HeisenbergSpin) = SVector(0.0, 0.0, 1.0)
@inline function Base.rand(rng::AbstractRNG, ::HeisenbergSpin)
    s, c = sincos(2π * rand(rng))
    z = 2.0 * rand(rng) - 1.0
    r = sqrt(1.0 - z * z)
    return SVector(r * c, r * s, z)
end
@inline propose_state(rng::AbstractRNG, spintype::HeisenbergSpin, s_old::SVector{3,Float64}) =
    rand(rng, spintype)

"Spin-space inner product: the one hook that makes the interactions model-generic."
@inline _dot(a::Real, b::Real) = a * b
@inline _dot(a::Complex, b::Complex) = real(conj(a) * b)
@inline _dot(a::SVector{3,Float64}, b::SVector{3,Float64}) = dot(a, b)

# Int8 spins accumulate in Int: Int8 storage for cache locality, exact native-width sums.
@inline _acc_zero(::Type{Int8}) = 0
@inline _acc_zero(::Type{T}) where T = zero(T)

@inline _spin_sum_delta(s_new::Int8, s_old::Int8) = Int(s_new) - Int(s_old)
@inline _spin_sum_delta(s_new, s_old) = s_new - s_old
