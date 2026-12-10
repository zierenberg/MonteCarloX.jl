#### Collectives ####
#
# Named by DIRECTION, with identical semantics on every backend: mutate the destination, return
# it. Every collective is a verb, and no plain accessor communicates -- so wrapping an accessor
# in `if is_root` can never deadlock, while these must be called by every worker.
#
# The old `merge!(values, op, pc)` extension disagreed across backends -- Threads returned
# `reduce(op, values)` and mutated nothing, MPI did an in-place `Allreduce!` -- so no call site
# was portable. It also wore `Base.merge!`'s name without its contract.

"""
    reduce_to_root!(pop, values, op = +)
    reduce_to_root!(pop, get, op = +)

Combine one quantity across members into the root's copy. Every worker must call it.

`values` is a plain array each worker has been accumulating into -- per-pair exchange tallies, a
per-rung histogram. Under Threads the members already share it, so there is nothing to move;
under MPI it is reduced in place onto the root.

`get(logweight)` instead names a quantity inside each member's log-weight -- pass
`MonteCarloX.histogram` to pool visit statistics. Only the root holds the result afterwards; use
[`broadcast_from_root!`](@ref) to send the refined version back.
"""
reduce_to_root!(pop::Population{ThreadsBackend}, values::AbstractArray, op = +) = values

function reduce_to_root!(pop::Population{<:MPIBackend}, values::AbstractArray, op = +)
    MPI.Reduce!(values, op, pop.backend.comm; root=pop.backend.root)
    return values
end

function reduce_to_root!(pop::Population{ThreadsBackend}, get, op = +)
    r = first(members(pop))
    dst = get_values(get(logweight(pop.samplers[_local(pop, r)])))
    for i in members(pop)
        i == r && continue
        dst .= op.(dst, get_values(get(logweight(pop.samplers[_local(pop, i)]))))
    end
    return dst
end

function reduce_to_root!(pop::Population{<:MPIBackend}, get, op = +)
    dst = get_values(get(logweight(first(pop.samplers))))
    for sampler in Iterators.drop(pop.samplers, 1)
        dst .= op.(dst, get_values(get(logweight(sampler))))
    end
    MPI.Reduce!(dst, op, pop.backend.comm; root=pop.backend.root)
    return dst
end

"""
    broadcast_from_root!(pop, get)

Copy one quantity from the root member to all the others, so every chain samples under the same
refined weights. Every worker must call it.
"""
function broadcast_from_root!(pop::Population{ThreadsBackend}, get)
    r = first(members(pop))
    src = get_values(get(logweight(pop.samplers[_local(pop, r)])))
    for i in members(pop)
        i == r && continue
        get_values(get(logweight(pop.samplers[_local(pop, i)]))) .= src
    end
    return src
end

function broadcast_from_root!(pop::Population{<:MPIBackend}, get)
    src = get_values(get(logweight(first(pop.samplers))))
    MPI.Bcast!(src, pop.backend.root, pop.backend.comm)
    for sampler in Iterators.drop(pop.samplers, 1)
        get_values(get(logweight(sampler))) .= src
    end
    return src
end

"""
    gather_to_root(pop, per_member) -> Vector

Collect a per-member container onto the root, in global member order. Every worker must call it;
the root gets all `size(pop)` entries, the others an empty vector.

This is how a measurement that belongs to a ladder position rather than to a member comes back
together -- each member appends `(indices(pop)[i], value)` to its own trace, and the grouping
happens afterwards with [`group_samples`](@ref). A forgotten `gather_to_root` leaves visibly empty
traces, where a forgotten sum would leave a plausible wrong average.
"""
gather_to_root(pop::Population{ThreadsBackend}, per_member::AbstractVector) = per_member

function gather_to_root(pop::Population{<:MPIBackend}, per_member::AbstractVector)
    length(per_member) == size(pop) || throw(ArgumentError(
        "expected one entry per member ($(size(pop))), got $(length(per_member))"))
    chunks = MPI.gather(per_member[members(pop)], pop.backend.comm; root=pop.backend.root)
    is_root(pop) || return similar(per_member, 0)
    return reduce(vcat, chunks)
end

"""
    merge_statistics!(pop)

Pool the recorded statistics of every member onto the root -- the flat-histogram collective.
Sugar for [`reduce_to_root!`](@ref) over [`MonteCarloX.histogram`](@ref).
"""
merge_statistics!(pop::Population) = reduce_to_root!(pop, histogram, +)

"""
    distribute_logweight!(pop)

Send the root's refined weights back to every member. Sugar for
[`broadcast_from_root!`](@ref) over the weight table.
"""
distribute_logweight!(pop::Population) = broadcast_from_root!(pop, table)

"""
    wham(pop; kwargs...) -> (x, log_g)

Solve for the one log-density consistent with what every member of `pop` has learned, over the
union of the coordinates they cover. Every worker must call it; the root gets the result, the
others empty vectors.

Each member contributes the histogram of what it visited and the log-weight it sampled under,
which is all [`wham`](@ref) needs. One operation covers several methods: windowed Wang-Landau
members hold different slices of the spectrum and are tied together through their overlaps,
while parallel multicanonical members hold the same range and are pooled. Nothing has to be
padded, because outside its own window a member's log-weight is `-Inf` and its histogram has no
bin, so it drops out of both sums by itself.

For a Wang-Landau member the result is the density of states; the corresponding log-weight is
its negative. `kwargs` are forwarded to the array form.

Members whose log-weight carries no histogram — a plain Boltzmann ladder — have nothing to
contribute here; group those samples by ladder index first and call the array form directly with
the ladder's own log-weights as sources.
"""
function wham(pop::Population; kwargs...)
    local_h = [histogram(sampler) for sampler in samplers(pop)]
    local_w = [logweight(sampler) for sampler in samplers(pop)]
    hs = Vector{eltype(local_h)}(undef, size(pop))
    ws = Vector{eltype(local_w)}(undef, size(pop))
    for (k, i) in enumerate(members(pop))
        hs[i] = local_h[k]
        ws[i] = local_w[k]
    end
    gathered_h = gather_to_root(pop, hs)
    gathered_w = gather_to_root(pop, ws)
    is_root(pop) || return (Float64[], Float64[])
    return wham(gathered_h, gathered_w; kwargs...)
end
