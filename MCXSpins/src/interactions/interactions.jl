# ── Interactions: the energy terms of a spin system ───────────────────────────
#
# An INTERACTION is one energy term; its COUPLINGS are the constants inside (J, h, Δ, κ);
# the PARTNERS of site i are the sites the interaction connects it to. Each interaction owns
# (a) its couplings, (b) its own index structure (partner tables, sparse J_ij — there is no
# system-level "topology" axis), and (c) a CACHE holding the term's value BEFORE the coupling
# is applied (Σ_{<ij>}σσ before J, Σσ before h, Σσ² before Δ). For discrete spins these sums
# are exact integers: caches never drift, total energy is O(1), and with integer J the whole
# ΔE chain stays in Int — enabling tabulated acceptance with zero exp() calls (see
# MCXSpins/benchmarks/benchmark_mcxspins.jl).
#
# CHANGE PROTOCOL: a proposed spin change implies, for every interaction term, a DELTA — the
# term's own change record (for cached terms the change of the coupling-free sum, for
# cache-free asymmetric terms the dynamical ΔE itself). Deltas are computed exactly ONCE per
# proposal and flow through the generic spin_flip! hooks (delta_interactions →
# accept! → modify!), so no partner sum is ever evaluated twice. Every interaction
# implements
#
#     delta(t, spins, i, s_new)  — the term's delta for setting spin i to s_new
#     energy(t, δ)               — ΔE implied by δ (couplings are applied HERE)
#     commit!(t, δ)              — apply δ on acceptance (default: cache.val += δ;
#                                  no-op override for cache-free terms)
#     energy(t)                  — O(1) from the cache
#     recompute!(t, spins)       — O(N) cache rebuild (reference)
#
# plus, optionally, the two-site variant delta(t, spins, (i,j), (si',sj')) for Kawasaki
# exchange. Each function extends to the whole interaction tuple by multiple dispatch
# (compile-time unrolled recursion — no parallel underscore helpers).
#
# SYMMETRY TRAIT: every interaction declares symmetry() ∈ {SymmetricCoupling,
# AsymmetricCoupling}. Symmetric terms derive from a proper Hamiltonian; their caches are
# exact energy bookkeeping. Asymmetric terms break detailed balance and have NO Hamiltonian —
# they are CACHE-FREE, and energy(t) throws.
# Energy-like quantities for such systems (e.g. ½ΣᵢEᵢ) are OBSERVABLES: compute them from the
# spins in measurement code, they do not belong in the system.

abstract type AbstractInteraction end

struct SymmetricCoupling end     # proper Hamiltonian term: cache = exact energy bookkeeping
struct AsymmetricCoupling end    # detailed balance broken: no Hamiltonian, no cache

symmetry(::AbstractInteraction) = SymmetricCoupling()

# Cache holding the term's coupling-free sum (Int-exact for discrete spins).
mutable struct Cache{T}
    val::T
end

# Default commit: add the term's delta to its cache. Cache-free interactions override
# with a no-op.
@inline commit!(t::AbstractInteraction, δ) = (t.cache.val += δ; nothing)

# Neighborhood sum over any adjacency container (NTuple or Vector entries), one method for all
# spin types.
@inline function partner_sum(partners::Vector, spins::Vector{T}, i) where T
    nb = @inbounds partners[i]
    acc = _acc_zero(T)
    @inbounds for j in nb
        acc += spins[j]
    end
    return acc
end

# Halve the double-counted pair sum: exact (÷) for Int caches, float division otherwise.
@inline _half(x::Integer) = x ÷ 2
@inline _half(x) = x / 2

# ── Tuple extension by multiple dispatch ──────────────────────────────────────
#
# The per-term functions extend to interaction tuples of ANY length by structural recursion:
# `first(ints)` handles term 1 and the call on `Base.tail(ints)` (the remaining N−1 terms)
# recurses until a base case. The tuple length is a type parameter, so the compiler unrolls
# the recursion completely — allocation-free, fixed left-to-right order, no runtime loop.
#
# Two kinds of base case appear below, deliberately:
#   • empty tuple `Tuple{}` where the neutral element is type-agnostic ((), nothing);
#   • ONE-element tuple `Tuple{Any}` for the summing functions, so the sum of an all-Int
#     chain stays Int (an empty base case would inject `+ 0.0` and promote — losing the
#     tabulated-acceptance property) .

# Default observable name per interaction type: the coupling-free sum the term caches IS an
# observable, it just needs saying. A model carrying two terms of the same type must name them
# at construction -- `SpinSystem(spintype, (E_nn = …, E_nnn = …), N)`.
function observable end

# CONSTRUCTION-TIME SHAPE AGREEMENT: a term's data lives either in spin space (a uniform
# field) or per site (a site-dependent field, a coupling matrix), and only the assembled system
# knows the spin type and the site count. Checking there turns what would otherwise surface as
# a BoundsError or a MethodError at the first update into a message at construction. Default:
# nothing to agree on.
check_shape(::AbstractInteraction, spintype, N) = nothing
check_shape(ints::NamedTuple, spintype, N) =
    (foreach(t -> check_shape(t, spintype, N), values(ints)); nothing)

# Does `h` live in the same space as a spin, i.e. is ⟨σ, h⟩ defined?
_in_spin_space(spintype, h) = applicable(_dot, one_state(spintype), h)

named_interactions(ints::NamedTuple) = ints
function named_interactions(ints::Tuple)
    names = map(observable, ints)
    allunique(names) || throw(ArgumentError(
        "two interactions share the default observable name; name them at construction, " *
        "e.g. SpinSystem(spintype, (E_nn = pair1, E_nnn = pair2), N). Got $(names)."))
    return NamedTuple{names}(ints)
end

# The named forms delegate to the positional ones, so the unrolled recursion and its
# Int-preserving `Tuple{Any}` base cases below stay exactly as they are.
@inline delta(ints::NamedTuple, spins, i, s_new) =
    NamedTuple{keys(ints)}(delta(values(ints), spins, i, s_new))
@inline energy(ints::NamedTuple, δs::NamedTuple) = energy(values(ints), values(δs))
@inline commit!(ints::NamedTuple, δs::NamedTuple) = commit!(values(ints), values(δs))
@inline energy(ints::NamedTuple) = energy(values(ints))
@inline partners(ints::NamedTuple, i) = partners(values(ints), i)
@inline recompute!(ints::NamedTuple, spins) = recompute!(values(ints), spins)
@inline symmetry(ints::NamedTuple) = symmetry(values(ints))
@inline is_hamiltonian(ints::NamedTuple) = is_hamiltonian(values(ints))

@inline delta(ints::Tuple, spins, i, s_new) =
    (delta(first(ints), spins, i, s_new), delta(Base.tail(ints), spins, i, s_new)...)
@inline delta(::Tuple{}, spins, i, s_new) = ()

@inline energy(ints::Tuple{Any}, δs::Tuple{Any}) = energy(ints[1], δs[1])
@inline energy(ints::Tuple, δs::Tuple) =
    energy(first(ints), first(δs)) + energy(Base.tail(ints), Base.tail(δs))

@inline commit!(ints::Tuple, δs::Tuple) =
    (commit!(first(ints), first(δs)); commit!(Base.tail(ints), Base.tail(δs)))
@inline commit!(::Tuple{}, ::Tuple{}) = nothing

@inline energy(ints::Tuple{Any}) = energy(ints[1])
@inline energy(ints::Tuple) = energy(first(ints)) + energy(Base.tail(ints))

# ── Partner queries (setup/observable utilities — not hot-path) ───────────────

"""
    partners(t, i)
    partners(sys, i)

Sites that interaction `t` (or any interaction of `sys`) connects to site `i`. On-site terms
return `()`. The system-level query concatenates the terms' partner lists WITHOUT
deduplication (two terms may both list a site). For observables, cluster construction, and
parallel scheduling; the dynamics itself never calls this.
"""
partners(::AbstractInteraction, i) = ()                       # on-site terms have no partners

partners(ints::Tuple, i) = (partners(first(ints), i)..., partners(Base.tail(ints), i)...)
partners(::Tuple{}, i) = ()
