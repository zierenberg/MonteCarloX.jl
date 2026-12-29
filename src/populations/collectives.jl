@inline _allreduce_ranks!(::Population{ThreadsBackend}, a::AbstractArray, op) = a

function _allreduce_ranks!(pop::Population{<:MPIBackend}, a::AbstractArray, op)
    MPI.Allreduce!(a, op, pop.backend.comm)
    return a
end

@inline _reduce_ranks!(::Population{ThreadsBackend}, a::AbstractArray, op) = a

function _reduce_ranks!(pop::Population{<:MPIBackend}, a::AbstractArray, op)
    MPI.Reduce!(a, op, pop.backend.comm; root=pop.backend.root)
    return a
end

@inline _broadcast_ranks!(::Population{ThreadsBackend}, a::AbstractArray) = a

function _broadcast_ranks!(pop::Population{<:MPIBackend}, a::AbstractArray)
    MPI.Bcast!(a, pop.backend.root, pop.backend.comm)
    return a
end

"""
    reduce_to_root!(pop, get, op = +)

Fold the per-member array `values(get(sampler))` onto the root member with `op` -- pass
`MonteCarloX.histogram` to pool visit statistics. Every rank must call it.

The result lands in the root member's own array, where an `on_root` [`adapt!`](@ref) reads it,
and stays there until the next [`reset!`](@ref). Every other member keeps its own values, on
every backend. [`broadcast_from_root!`](@ref) sends the refined version back.

Per-member values fold with `with_parallel(pop; combine)`, per-member containers collect with
[`gather_to_root`](@ref).
"""
function reduce_to_root!(pop::Population, get, op = +)
    dst = values(get(first(pop.samplers)))
    pool = copy(dst)
    for sampler in Iterators.drop(pop.samplers, 1)
        pool .= op.(pool, values(get(sampler)))
    end
    _reduce_ranks!(pop, pool, op)
    is_root(pop) && (dst .= pool)
    return dst
end

"""
    broadcast_from_root!(pop, get)

Copy `values(get(sampler))` from the root member to every other member, so every chain samples
under the same refined weights. Every rank must call it.
"""
function broadcast_from_root!(pop::Population, get)
    src = values(get(first(pop.samplers)))
    _broadcast_ranks!(pop, src)
    for sampler in Iterators.drop(pop.samplers, 1)
        values(get(sampler)) .= src
    end
    return src
end

"""
    gather_to_root(pop, per_member) -> Vector

Collect a per-member container onto the root, in global member order. Every rank must call it;
the root gets a new vector of all `size(pop)` entries, the others an empty one. `per_member`
itself is never written, on either backend.

This is how a measurement that belongs to a schedule position rather than to a member comes back
together -- each member records the schedule position it held as the sample's label, the pairs
gather in one collective, and the sorting happens afterwards with [`sort_samples`](@ref):

```julia
sort_samples(gather_to_root(pop, [(labels(o), data(o, :E)) for o in obs]), size(pop))
```

A forgotten `gather_to_root` leaves visibly empty traces, where a forgotten sum would leave a
plausible wrong average.
"""
gather_to_root(::Population{ThreadsBackend}, per_member::AbstractVector) = copy(per_member)

function gather_to_root(pop::Population{<:MPIBackend}, per_member::AbstractVector)
    length(per_member) == size(pop) || throw(ArgumentError(
        "expected one entry per member ($(size(pop))), got $(length(per_member))"))
    chunks = MPI.gather(per_member[members(pop)], pop.backend.comm; root=pop.backend.root)
    is_root(pop) || return similar(per_member, 0)
    return reduce(vcat, chunks)
end

"""
    merge_statistics!(pop)

Pool every member's recorded statistics onto the root -- counts added, coverage unioned, the
flat-histogram collective. Both land in the root member's own objects, where an `on_root`
[`adapt!`](@ref) reads them, and the counts are cleared by the next [`reset!`](@ref).
"""
function merge_statistics!(pop::Population)
    reduce_to_root!(pop, histogram, +)
    reduce_to_root!(pop, visited, |)
    return pop
end

"""
    distribute_logweight!(pop)

Send the root's refined weights back to every member. Sugar for
[`broadcast_from_root!`](@ref) over the log-weight values.
"""
distribute_logweight!(pop::Population) = broadcast_from_root!(pop, _adaptive_logweight)
