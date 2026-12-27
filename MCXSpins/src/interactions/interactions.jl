abstract type AbstractInteraction end

struct SymmetricCoupling end
struct AsymmetricCoupling end

"""
    symmetry(t) -> SymmetricCoupling() | AsymmetricCoupling()

Whether `t` derives from a proper Hamiltonian. Asymmetric terms break detailed balance, carry
no cache, and make `energy(t)` throw.
"""
symmetry(::AbstractInteraction) = SymmetricCoupling()

@inline commit!(t::AbstractInteraction, δ) = (t.cache[] += δ; nothing)

"""
    observable(t) -> Symbol

Name of the coupling-free sum `t` caches (`:E_pair`, `:M`, `:M2`, …). Two terms of the same
type must be named at construction: `SpinSystem(spintype, (E_nn = …, E_nnn = …), N)`.
"""
function observable end

@inline function partner_sum(partners::Vector, spins::Vector{T}, i) where T
    nb = @inbounds partners[i]
    acc = _acc_zero(T)
    @inbounds for j in nb
        acc += spins[j]
    end
    return acc
end

@inline _half(x::Integer) = x ÷ 2
@inline _half(x) = x / 2

@inline delta(ints::NamedTuple, spins, i, s_new) =
    NamedTuple{keys(ints)}(delta(values(ints), spins, i, s_new))
@inline energy(ints::NamedTuple, δs::NamedTuple) = energy(values(ints), values(δs))
@inline commit!(ints::NamedTuple, δs::NamedTuple) = commit!(values(ints), values(δs))
@inline energy(ints::NamedTuple) = energy(values(ints))
@inline partners(ints::NamedTuple, i) = partners(values(ints), i)

@inline delta(ints::Tuple, spins, i, s_new) =
    (delta(first(ints), spins, i, s_new), delta(Base.tail(ints), spins, i, s_new)...)
@inline delta(::Tuple{}, spins, i, s_new) = ()

# Summing walks bottom out on ONE element: an empty base case would inject `+ 0.0`, promoting
# an all-Int chain and losing tabulated acceptance.
@inline energy(ints::Tuple{Any}, δs::Tuple{Any}) = energy(ints[1], δs[1])
@inline energy(ints::Tuple, δs::Tuple) =
    energy(first(ints), first(δs)) + energy(Base.tail(ints), Base.tail(δs))

@inline commit!(ints::Tuple, δs::Tuple) =
    (commit!(first(ints), first(δs)); commit!(Base.tail(ints), Base.tail(δs)))
@inline commit!(::Tuple{}, ::Tuple{}) = nothing

@inline energy(ints::Tuple{Any}) = energy(ints[1])
@inline energy(ints::Tuple) = energy(first(ints)) + energy(Base.tail(ints))

"Interactions keyed by [`observable`](@ref) name, so a log-weight can ask for a term by name."
named_interactions(ints::NamedTuple) = ints
function named_interactions(ints::Tuple)
    names = map(observable, ints)
    allunique(names) || throw(ArgumentError(
        "two interactions share the default observable name; name them at construction, " *
        "e.g. SpinSystem(spintype, (E_nn = pair1, E_nnn = pair2), N). Got $(names)."))
    return NamedTuple{names}(ints)
end

"Agreement between a term's data shape and the system's spin type and site count."
check_shape(::AbstractInteraction, spintype, N) = nothing
check_shape(ints::NamedTuple, spintype, N) =
    foreach(t -> check_shape(t, spintype, N), values(ints))

_in_spin_space(spintype, h) = applicable(_dot, one_state(spintype), h)

"""
    partners(t, i)
    partners(sys, i)

Sites that interaction `t` (or any interaction of `sys`) connects to site `i`; on-site terms
return `()`. The system-level query concatenates the terms' lists without deduplication. A
setup and observable utility — the dynamics never calls it.
"""
partners(::AbstractInteraction, i) = ()

partners(ints::Tuple, i) = (partners(first(ints), i)..., partners(Base.tail(ints), i)...)
partners(::Tuple{}, i) = ()
