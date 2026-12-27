struct SpinFlip end
@inline reflect(::SpinFlip, s::Int8) = -s
@inline component(::SpinFlip, s::Int8) = Int(s)

struct PlaneReflection{V}
    r::V
end
@inline reflect(R::PlaneReflection, s) = s - 2 * _dot(s, R.r) * R.r
@inline component(R::PlaneReflection, s) = _dot(s, R.r)

random_reflection(rng::AbstractRNG, ::Spin) = SpinFlip()
random_reflection(rng::AbstractRNG, ::XYSpin) = PlaneReflection(cis(2π * rand(rng)))
random_reflection(rng::AbstractRNG, spintype::HeisenbergSpin) =
    PlaneReflection(rand(rng, spintype))

assert_clusterable(t::AbstractInteraction) =
    error("cluster updates: $(typeof(t)) is not supported")
assert_clusterable(::PairInteraction) = nothing
assert_clusterable(::PairInteractionMatrix{TJ,SymmetricCoupling}) where TJ = nothing
assert_clusterable(::CrystalField) = nothing
assert_clusterable(t::ExternalField) = iszero(t.h) ? nothing :
    error("cluster updates: external field breaks the flip symmetry (ghost site not implemented)")
assert_clusterable(ints::NamedTuple) = foreach(assert_clusterable, values(ints))

"""
    AbstractClusterUpdate

A cluster scheme owns its buffers and statistics, never an rng or a target. New schemes
implement `build_cluster!` and `flipmask`, and may override `bond_probability` or
[`involution`](@ref).
"""
abstract type AbstractClusterUpdate end

"""
    ClusterMove(sys, rng, logweight, involution)

The one collective move being built: everything the bond tests read, bundled so that `grow!`
and `percolate!` take only the scheme and the site they act on.
"""
struct ClusterMove{S<:SpinSystem, R<:AbstractRNG, L, V}
    sys::S
    rng::R
    logweight::L
    involution::V
end

"""
    involution(scheme, rng, sys)

The symmetry operation the move applies. Defaults to a random reflection of the spin type,
which satisfies ⟨s,t⟩ − ⟨reflect(R,s), t⟩ = 2·component(R,s)·component(R,t).
"""
@inline involution(::AbstractClusterUpdate, rng::AbstractRNG, sys) =
    random_reflection(rng, sys.spintype)

"""
    bond_probability(scheme, Δ)

Fortuin–Kasteleyn bond activation for a log-weight change `Δ`. Equals
`1 - acceptance_probability(MetropolisBalance(), Δ)`: a bond is kept exactly when Metropolis
would have rejected breaking it, which is what makes the move rejection-free.
"""
@inline bond_probability(::AbstractClusterUpdate, Δ::Real) = Δ < 0 ? -expm1(Δ) : 0.0

@inline function activates(scheme::AbstractClusterUpdate, move::ClusterMove, Δ_arg)
    p = bond_probability(scheme, logweight(move.logweight, Δ_arg))
    return p > 0 && rand(move.rng) < p
end

"""
    cluster_statistics(scheme) -> NamedTuple

`moves`, plus what the scheme measures: `mean_size` ([`Wolff`](@ref)) or `mean_clusters`
([`SwendsenWang`](@ref)).
"""
function cluster_statistics end

"""
    cluster_update!(sys, sampler, scheme) -> Int

One collective move: grow the cluster(s) through the activated bonds and reflect them,
returning the scheme's size measure. Bonds are tested on the unflipped configuration, so each
is tested once.

σ = 0 sites never join a cluster, so Blume–Capel conserves its zero count under pure cluster
moves: interleave with [`spin_flip!`](@ref) for ergodicity.
"""
function cluster_update!(sys::SpinSystem, sampler::AbstractAcceptSampler,
                         scheme::AbstractClusterUpdate)
    assert_clusterable(sys.interactions)
    assert_linear(logweight(sampler), "cluster updates")
    spins = sys.spins
    R = involution(scheme, sampler.rng, sys)
    n = build_cluster!(scheme, ClusterMove(sys, sampler.rng, logweight(sampler), R))
    mask = flipmask(scheme)
    @inbounds for i in eachindex(spins)
        mask[i] && (spins[i] = reflect(R, spins[i]))
    end
    recompute_all!(sys)
    scheme.moves += 1
    return n
end

"""
    Wolff()

Grow one cluster from a random seed and reflect it. Apply with [`cluster_update!`](@ref).
"""
mutable struct Wolff <: AbstractClusterUpdate
    in_cluster::BitVector
    stack::Vector{Int}
    moves::Int
    summed_size::Int
end
Wolff() = Wolff(falses(0), Int[], 0, 0)

@inline flipmask(scheme::Wolff) = scheme.in_cluster

cluster_statistics(scheme::Wolff) =
    (moves = scheme.moves,
     mean_size = scheme.moves == 0 ? 0.0 : scheme.summed_size / scheme.moves)

# Explicit recursion, not `foreach`: this runs per popped site, where the closure
# costs a measured 8% per Wolff move.
@inline grow!(::AbstractInteraction, ::Wolff, ::ClusterMove, i, c_i) = nothing
@inline grow!(ints::NamedTuple, scheme::Wolff, move::ClusterMove, i, c_i) =
    grow!(values(ints), scheme, move, i, c_i)
@inline grow!(ints::Tuple, scheme::Wolff, move::ClusterMove, i, c_i) =
    (grow!(first(ints), scheme, move, i, c_i); grow!(Base.tail(ints), scheme, move, i, c_i))
@inline grow!(::Tuple{}, ::Wolff, ::ClusterMove, i, c_i) = nothing
@inline function grow!(t::PairInteraction, scheme::Wolff, move::ClusterMove, i, c_i)
    in_cluster, stack, spins = scheme.in_cluster, scheme.stack, move.sys.spins
    twoJ = 2 * t.J
    @inbounds for j in t.partners[i]
        if !in_cluster[j] && activates(scheme, move, twoJ * c_i * component(move.involution, spins[j]))
            in_cluster[j] = true
            push!(stack, j)
        end
    end
    return nothing
end
@inline function grow!(t::PairInteractionMatrix{TJ,SymmetricCoupling}, scheme::Wolff,
                       move::ClusterMove, i, c_i) where TJ
    in_cluster, stack, spins, J = scheme.in_cluster, scheme.stack, move.sys.spins, t.J
    @inbounds for ptr in J.colptr[i]:(J.colptr[i+1]-1)
        j = J.rowval[ptr]
        (j == i || in_cluster[j]) && continue
        if activates(scheme, move, 2 * J.nzval[ptr] * c_i * component(move.involution, spins[j]))
            in_cluster[j] = true
            push!(stack, j)
        end
    end
    return nothing
end

function build_cluster!(scheme::Wolff, move::ClusterMove)
    spins = move.sys.spins
    length(scheme.in_cluster) == length(spins) || (scheme.in_cluster = falses(length(spins)))
    fill!(scheme.in_cluster, false)
    empty!(scheme.stack)
    seed = pick_site(move.rng, length(spins))
    scheme.in_cluster[seed] = true
    push!(scheme.stack, seed)
    size = 0
    while !isempty(scheme.stack)
        i = pop!(scheme.stack)
        size += 1
        c_i = component(move.involution, @inbounds spins[i])
        grow!(move.sys.interactions, scheme, move, i, c_i)
    end
    scheme.summed_size += size
    return size
end

"""
    SwendsenWang()

Percolate every bond, then reflect each cluster independently with probability 1/2. Apply with
[`cluster_update!`](@ref).
"""
mutable struct SwendsenWang <: AbstractClusterUpdate
    parent::Vector{Int}
    flip_root::BitVector
    decided::BitVector
    flip_site::BitVector
    moves::Int
    summed_clusters::Int
end
SwendsenWang() = SwendsenWang(Int[], falses(0), falses(0), falses(0), 0, 0)

@inline flipmask(scheme::SwendsenWang) = scheme.flip_site

cluster_statistics(scheme::SwendsenWang) =
    (moves = scheme.moves,
     mean_clusters = scheme.moves == 0 ? 0.0 : scheme.summed_clusters / scheme.moves)

"Union-find with path halving."
function find_root!(parent::Vector{Int}, i::Int)
    @inbounds while parent[i] != i
        parent[i] = parent[parent[i]]
        i = parent[i]
    end
    return i
end

percolate!(::AbstractInteraction, ::SwendsenWang, ::ClusterMove) = nothing
function percolate!(t::PairInteraction, scheme::SwendsenWang, move::ClusterMove)
    parent, spins, R = scheme.parent, move.sys.spins, move.involution
    twoJ = 2 * t.J
    @inbounds for i in eachindex(spins), j in t.partners[i]
        j > i || continue
        if activates(scheme, move, twoJ * component(R, spins[i]) * component(R, spins[j]))
            parent[find_root!(parent, i)] = find_root!(parent, j)
        end
    end
    return nothing
end
function percolate!(t::PairInteractionMatrix{TJ,SymmetricCoupling}, scheme::SwendsenWang,
                    move::ClusterMove) where TJ
    parent, spins, R, J = scheme.parent, move.sys.spins, move.involution, t.J
    @inbounds for i in eachindex(spins), ptr in J.colptr[i]:(J.colptr[i+1]-1)
        j = J.rowval[ptr]
        j > i || continue
        if activates(scheme, move, 2 * J.nzval[ptr] * component(R, spins[i]) * component(R, spins[j]))
            parent[find_root!(parent, i)] = find_root!(parent, j)
        end
    end
    return nothing
end

function build_cluster!(scheme::SwendsenWang, move::ClusterMove)
    N = length(move.sys.spins)
    if length(scheme.parent) != N
        scheme.parent = collect(1:N)
        scheme.flip_root = falses(N)
        scheme.decided = falses(N)
        scheme.flip_site = falses(N)
    end
    parent = scheme.parent
    @inbounds for i in 1:N
        parent[i] = i
    end
    foreach(t -> percolate!(t, scheme, move), values(move.sys.interactions))
    fill!(scheme.decided, false)
    n_clusters = 0
    @inbounds for i in 1:N
        r = find_root!(parent, i)
        if !scheme.decided[r]
            scheme.decided[r] = true
            scheme.flip_root[r] = rand(move.rng, Bool)
            n_clusters += 1
        end
        scheme.flip_site[i] = scheme.flip_root[r]
    end
    scheme.summed_clusters += n_clusters
    return n_clusters
end
