# ── SpinSystem: a spin type + a tuple of interactions ─────────────────────────
#
# A system is
#
#     SpinSystem(spintype, interactions::Tuple)
#
# where `spintype` fixes the local degree of freedom (value set, storage, proposal — see
# spin_types.jl) and each interaction owns its couplings, index structure, and cache (see
# interactions/). The system plugs into the generic spin_flip! via the standard hooks
# (propose_state → delta_interactions → accept! → modify!).

"""
    SpinSystem(spintype, interactions::Tuple; geometry=nothing)

Spin system composed of a spin type and a tuple of interaction terms, e.g.

    SpinSystem(Spin(1), (PairInteraction(J, partners), CrystalField(Δ)))

Starts in the all-up reference state; use [`init!`](@ref). The
SpinSystem is immutable: the mutable pieces (interaction caches, running spin sum) live in
`Cache` cells. 

Per default, the system tracks the total spin sum Σσ (magnetization) in a cache for O(1) access. To disable this, pass `track_magnetization=false` (the system then has no `:M` term and recomputes the magnetization in O(N) on demand).
"""
struct SpinSystem{V, S<:SpinType, I<:NamedTuple, G} <: AbstractSpinSystem
    spins::Vector{V}
    spintype::S
    interactions::I
    geometry::G      # PASSIVE metadata (dims tuple, graph, or nothing) for observables and
                     # parallel scheduling — the dynamics never reads it; topology used by the
                     # dynamics lives inside the interactions
end

function SpinSystem(spintype::SpinType, interactions, N::Integer; geometry=nothing,
                    track_magnetization::Bool=true)
    spins = fill(one_state(spintype), N)
    ints = named_interactions(interactions)
    # h = 0 in spin space; the cache is typed like Σσ, not like a single spin (Int8 would
    # overflow past 127 sites)
    track_magnetization && !haskey(ints, :M) &&
        (ints = (; ints..., M = ExternalField(zero(one_state(spintype)),
                                              Cache(zero(_spin_sum(spins))))))
    check_shape(ints, spintype, N)
    return recompute_all!(SpinSystem(spins, spintype, ints, geometry))
end

# ── Hooks for the generic spin_flip! ──────────────────────────────────────────
#
# δs holds one delta per interaction term, computed ONCE in delta_interactions and then used
# twice: to score the move and, on acceptance, to commit the term caches (four-argument
# modify!). Only the system-level updates hold a δs, so only they call that form; the
# three-argument modify!(sys, i, s_new) below remains the raw-state entry point (heat bath,
# n-fold way, tests) and computes δs itself.

# Fetch the current state at site i and hand it to the spin type's proposal. Any extra proposal
# parameter (e.g. the XY rotation half-width Δθ) passes straight through.
@inline propose_state(rng::AbstractRNG, sys::SpinSystem, i, params...) =
    propose_state(rng, sys.spintype, (@inbounds sys.spins[i]), params...)

@inline delta_interactions(sys::SpinSystem, i, s_new) = delta(sys.interactions, sys.spins, i, s_new)

# What a log-weight asks the system for, by name. Exactly two cases: the energy is the walk
# over every term, anything else is one term's own observable.
@inline MonteCarloX.delta_observable(sys::SpinSystem, ::Val{:E}, i, s_new) =
    energy(sys.interactions, delta_interactions(sys, i, s_new))
@inline MonteCarloX.delta_observable(sys::SpinSystem, ::Val{:arg}, i, s_new) =
    MonteCarloX.delta_observable(sys, Val(:E), i, s_new)   # MonteCarloX's unnamed default

@inline function MonteCarloX.delta_observable(sys::SpinSystem, ::Val{name}, i, s_new) where {name}
    haskey(sys.interactions, name) || throw(ArgumentError(
        "a spin system has no local rule for observable :$(name); it serves :E (the walk over " *
        "all terms) and its terms $(keys(sys.interactions))"))
    return delta(sys.interactions[name], sys.spins, i, s_new)
end

@inline function MonteCarloX.modify!(sys::SpinSystem, i::Int, s_new, δs::NamedTuple)
    commit!(sys.interactions, δs)
    @inbounds sys.spins[i] = s_new
    return nothing
end
# Raw-state entry point (heat bath, n-fold way, tests, external drivers): compute δs here.
MonteCarloX.modify!(sys::SpinSystem, i::Int, s_new) = modify!(sys, i, s_new, delta_interactions(sys, i, s_new))

# ── Observables and bookkeeping ───────────────────────────────────────────────

"""
    energy(sys::SpinSystem; full=false)

Total energy: strictly O(1) from the interaction caches; throws if any term is cache-free,
i.e. if the system has no Hamiltonian (see [`is_hamiltonian`](@ref)). `full=true` rebuilds all
caches first (O(N) reference path).
"""
@inline energy(sys::SpinSystem; full=false) =
    (full && recompute_all!(sys); energy(sys.interactions))

"""
    magnetization(sys::SpinSystem; full=false)

Total spin sum Σσ. O(1) from the `:M` term's cache; a system built with
`track_magnetization=false` has no such term and recomputes in O(N). `full=true` always
recomputes.
"""
@inline magnetization(sys::SpinSystem; full=false) =
    (full || !haskey(sys.interactions, :M)) ? _spin_sum(sys.spins) : sys.interactions.M.cache.val

"""
    is_hamiltonian(sys::SpinSystem)

Whether every interaction derives from a proper Hamiltonian (no asymmetric couplings).
"""
is_hamiltonian(sys::SpinSystem) = all(t -> symmetry(t) isa SymmetricCoupling, sys.interactions)

# O(N) reference path: rebuild every interaction cache from the spins. Called at construction, by init!, and after cluster moves.
function recompute_all!(sys::SpinSystem)
    foreach(t -> recompute!(t, sys.spins), sys.interactions)
    return sys
end

"""
    init!(sys::SpinSystem, type::Symbol; rng=nothing)
    init!(sys::SpinSystem, spins::AbstractVector)

Initialize the configuration, either from a named scheme — `:up` (all `one_state`), `:down`
(all `-one_state`), `:zero` (all σ = 0; discrete spin types containing 0 only), or `:random`
(uniform draws, requires `rng`) — or from an explicit configuration. Rebuilds all caches.
"""
function init!(sys::SpinSystem, spins::AbstractVector)
    sys.spins .= spins
    return recompute_all!(sys)
end

function init!(sys::SpinSystem, type::Symbol; rng=nothing)
    if type == :up
        fill!(sys.spins, one_state(sys.spintype))
    elseif type == :down
        fill!(sys.spins, -one_state(sys.spintype))
    elseif type == :zero
        sys.spintype isa Spin && Int8(0) in states(sys.spintype) ||
            error("Initialization :zero requires a discrete spin type containing σ = 0")
        fill!(sys.spins, Int8(0))
    elseif type == :random
        @assert rng !== nothing "Random initialization requires rng"
        @inbounds for i in eachindex(sys.spins)
            sys.spins[i] = random_state(rng, sys.spintype)
        end
    else
        error("Unknown initialization type: $type")
    end
    return recompute_all!(sys)
end

# ── Geometry queries (setup/observable utilities — not hot-path) ──────────────

partners(sys::SpinSystem, i) = partners(sys.interactions, i)

# ── local-state and transition interfaces ─────────────────────────────────────

MonteCarloX.nsites(sys::SpinSystem) = length(sys.spins)
@inline MonteCarloX.local_state(sys::SpinSystem, i) = @inbounds sys.spins[i]

"""
    local_states(sys::SpinSystem{<:Any, <:Spin}, i)

All candidate values at site `i`, including its current value.
"""
@inline MonteCarloX.local_states(sys::SpinSystem{<:Any, <:Spin}, i) = states(sys.spintype)
MonteCarloX.local_states(sys::SpinSystem, i) =
    error("local states require a discrete spin type (Spin{S})")

"""
    local_alternatives(sys::SpinSystem{<:Any, <:Spin}, i)

All target states of site `i` except its current one, as a compile-time tuple (the
skip-current mapping: slot `a` holds `states[a]`, a collision with the current state maps
to the last state — each alternative appears exactly once).
"""
@inline MonteCarloX.local_alternatives(sys::SpinSystem{<:Any, <:Spin}, i) =
    _local_states(states(sys.spintype), @inbounds sys.spins[i])
@inline _local_states(sts::NTuple{N, Int8}, s::Int8) where N =
    ntuple(a -> (@inbounds sts[a] == s ? sts[N] : sts[a]), Val(N - 1))
MonteCarloX.local_alternatives(sys::SpinSystem, i) =
    error("local-transition events require a discrete spin type (Spin{S})")

"""
    geometry(sys)

Passive geometry metadata attached at construction: lattice dimensions (`NTuple`), a
`SimpleGraph`, or `nothing` (e.g. bare coupling matrices). For observables (structure
factor, correlation length) and parallel scheduling; the dynamics never reads it.
"""
geometry(sys::SpinSystem) = sys.geometry
