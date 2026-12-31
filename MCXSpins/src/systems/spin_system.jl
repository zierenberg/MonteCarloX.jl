"""
    SpinSystem(spintype, interactions, N; geometry=nothing, track_magnetization=false)

Spin system of `N` sites, composed of a spin type and a tuple of interaction terms, each
owning its couplings, index structure and cache:

    SpinSystem(Spin(1), (PairInteraction(J, partners), CrystalField(Δ)), N)

Starts in the all-up reference state; see [`init!`](@ref). `track_magnetization=true` adds a
`:M` term tracking Σσ, which makes [`magnetization`](@ref) O(1) at the price of one more delta
and cache commit on every move; without it the magnetization is summed in O(N) on demand, which
is the cheaper trade unless a log-weight is defined over `:M`. `geometry` is passive metadata
(see [`geometry`](@ref)).
"""
struct SpinSystem{V, S<:SpinType, I<:NamedTuple, G} <: AbstractSpinSystem
    spins::Vector{V}
    spintype::S
    interactions::I
    geometry::G
end

function SpinSystem(spintype::SpinType, interactions, N::Integer; geometry=nothing,
                    track_magnetization::Bool=false)
    spins = fill(one_state(spintype), N)
    ints = named_interactions(interactions)
    # The cache is typed like Σσ, not like a single spin: Int8 would overflow past 127 sites.
    track_magnetization && !haskey(ints, :M) &&
        (ints = (; ints..., M = ExternalField(zero(one_state(spintype)),
                                              Ref(zero(sum(spins))))))
    check_shape(ints, spintype, N)
    return recompute_all!(SpinSystem(spins, spintype, ints, geometry))
end

@inline propose_state(rng::AbstractRNG, sys::SpinSystem, i, params...) =
    propose_state(rng, sys.spintype, (@inbounds sys.spins[i]), params...)

@inline delta_interactions(sys::SpinSystem, i, s_new) = delta(sys.interactions, sys.spins, i, s_new)

@inline function modify!(sys::SpinSystem, i::Int, s_new, δs::NamedTuple)
    commit!(sys.interactions, δs)
    @inbounds sys.spins[i] = s_new
    return nothing
end
modify!(sys::SpinSystem, i::Int, s_new) =
    modify!(sys, i, s_new, delta_interactions(sys, i, s_new))

# What a log-weight asks for by name without a δs in hand (heat bath, n-fold way).
@inline delta_observable(sys::SpinSystem, ::Val{:E}, i, s_new) =
    energy(sys.interactions, delta_interactions(sys, i, s_new))
@inline delta_observable(sys::SpinSystem, ::Val{:x}, i, s_new) =
    delta_observable(sys, Val(:E), i, s_new)

@inline function delta_observable(sys::SpinSystem, ::Val{name}, i, s_new) where {name}
    haskey(sys.interactions, name) || throw(ArgumentError(
        "a spin system has no local rule for observable :$(name); it serves :E (the walk over " *
        "all terms) and its terms $(keys(sys.interactions))"))
    return delta(sys.interactions[name], sys.spins, i, s_new)
end

"""
    energy(sys::SpinSystem; full=false)

Total energy, O(1) from the interaction caches; throws if any term is cache-free, i.e. if the
system has no Hamiltonian (see [`is_hamiltonian`](@ref)). `full=true` rebuilds all caches first.
"""
@inline energy(sys::SpinSystem; full=false) =
    (full && recompute_all!(sys); energy(sys.interactions))

"""
    magnetization(sys::SpinSystem; full=false)

Total spin sum Σσ — O(1) from the `:M` cache, or O(N) under `track_magnetization=false`.
`full=true` always recomputes.
"""
@inline magnetization(sys::SpinSystem; full=false) =
    (full || !haskey(sys.interactions, :M)) ? sum(sys.spins) : sys.interactions.M.cache[]

"""
    observable_value(sys::SpinSystem, name::Symbol)

Cached value of the interaction term named `name` — `observable_value(sys, :M2)` for the Σσ² a
crystal field tracks. A measurement-time accessor ([`observable`](@ref) returns a term's *name*,
this its value); [`energy`](@ref) and [`magnetization`](@ref) are the two named shortcuts.
"""
observable_value(sys::SpinSystem, name::Symbol) = sys.interactions[name].cache[]

Base.show(io::IO, sys::SpinSystem) = print(io,
    "SpinSystem(", sys.spintype, ", ", keys(sys.interactions), ", ", length(sys),
    sys.geometry === nothing ? "" : "; geometry=$(sys.geometry)", ")")

"""
    is_hamiltonian(sys::SpinSystem)

Whether every interaction derives from a proper Hamiltonian (no asymmetric couplings).
"""
is_hamiltonian(sys::SpinSystem) = all(t -> symmetry(t) isa SymmetricCoupling, sys.interactions)

"O(N) reference path: rebuild every interaction cache from the spins."
function recompute_all!(sys::SpinSystem)
    foreach(t -> recompute!(t, sys.spins), values(sys.interactions))
    return sys
end

"""
    init!(sys::SpinSystem, scheme::Symbol; rng=nothing)
    init!(sys::SpinSystem, spins::AbstractVector)

Initialize the configuration from a named scheme — `:up`, `:down`, `:zero` (discrete spin types
containing σ = 0 only) or `:random` (requires `rng`) — or from an explicit configuration, and
rebuild all caches.
"""
function init!(sys::SpinSystem, spins::AbstractVector)
    sys.spins .= spins
    return recompute_all!(sys)
end

function init!(sys::SpinSystem, scheme::Symbol; rng=nothing)
    if scheme === :up
        fill!(sys.spins, one_state(sys.spintype))
    elseif scheme === :down
        fill!(sys.spins, -one_state(sys.spintype))
    elseif scheme === :zero
        sys.spintype isa Spin && Int8(0) in states(sys.spintype) ||
            error("init! :zero requires a discrete spin type containing σ = 0")
        fill!(sys.spins, Int8(0))
    elseif scheme === :random
        rng === nothing && error("init! :random requires an rng")
        @inbounds for i in eachindex(sys.spins)
            sys.spins[i] = rand(rng, sys.spintype)
        end
    else
        error("Unknown initialization scheme: $scheme (use :up, :down, :zero or :random)")
    end
    return recompute_all!(sys)
end

"""
    geometry(sys)

Passive metadata attached at construction: lattice dimensions (`NTuple`), a `SimpleGraph`, or
`nothing`. For observables and parallel scheduling; the dynamics reads only the topology inside
the interactions.
"""
geometry(sys::SpinSystem) = sys.geometry

partners(sys::SpinSystem, i) = partners(sys.interactions, i)

Base.length(sys::SpinSystem) = length(sys.spins)

"""
    local_alternatives(sys::SpinSystem{<:Any, <:Spin}, i)

All target states of site `i` except its current one, as a compile-time tuple: slot `a` holds
`states[a]`, and a collision with the current state maps to the last state.
"""
@inline local_alternatives(sys::SpinSystem{<:Any, <:Spin}, i) =
    _local_states(states(sys.spintype), @inbounds sys.spins[i])
@inline _local_states(sts::NTuple{N, Int8}, s::Int8) where N =
    ntuple(a -> (@inbounds sts[a] == s ? sts[N] : sts[a]), Val(N - 1))
local_alternatives(sys::SpinSystem, i) =
    error("local-transition events require a discrete spin type (Spin{S})")
