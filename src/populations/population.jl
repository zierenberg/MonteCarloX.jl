"""
    distribute(n, backend) -> UnitRange

The global indices of the `n` members this rank owns -- `1:n` under Threads, a contiguous block
under MPI, where `n` below the rank count is an error rather than an idle rank. Build the local
samplers and systems over it and one script serves both backends.

```julia
mine   = distribute(length(βs), backend)
chains = [MetropolisSampler(Xoshiro(seed + i), BoltzmannEnsemble(β = βs[i])) for i in mine]
```
"""
@inline distribute(n::Integer, ::ThreadsBackend) = 1:Int(n)

function distribute(n::Integer, backend::MPIBackend)
    p = size(backend)
    n >= p || throw(ArgumentError(
        "$(n) members over $(p) ranks would leave a rank idle; use at most $(n) ranks"))
    return _members_of(Int(n), p, rank(backend))
end

# Contiguous block of members for rank `r` (0-based); the first `n % p` ranks take one extra.
@inline function _members_of(n::Int, p::Int, r::Int)
    q, extra = divrem(n, p)
    lo = r * q + min(r, extra) + 1
    return lo:(lo + q + (r < extra) - 1)
end

"""
    Population(backend, samplers, systems)
    Population(backend, samplers)
    Population(backend, sampler, system)
    Population(backend, sampler)
    Population(f, backend, n)

A set of chains driven together. `samplers` and `systems` are the **local** part, contributed in
global rank order -- [`distribute`](@ref) gives the balanced split, any other is equally fine. A
lone sampler and system is the one-member-per-rank case, and systems may be omitted. `size(pop)`
is the total across ranks, [`members`](@ref) this rank's range.

The factory form builds member `i` from its **global** index, in order and once per locally owned
member -- deterministic, unlike [`with_parallel`](@ref). Return `(sampler, system)`, or a bare
sampler for no systems.

```julia
pop = Population(backend, chains, systems)
pop = Population(backend, length(βs)) do i
    (MetropolisSampler(Xoshiro(seed + i), BoltzmannEnsemble(β = βs[i])), IsingSystem([L, L]))
end
```
"""
mutable struct Population{B,A,S}
    backend       :: B
    samplers      :: Vector{A}
    systems       :: S
    member_bounds :: Vector{Int}   # rank r holds member_bounds[r+1]+1 : member_bounds[r+2]
    indices       :: Vector{Int}   # global: indices[i] is the log-weight member i now holds
    stage         :: Int
    steps         :: Vector{Int}   # per adjacent pair of the schedule
    accepted      :: Vector{Int}
end

_rank_counts(::ThreadsBackend, nmembers_rank::Int) = [nmembers_rank]
_rank_counts(b::MPIBackend, nmembers_rank::Int) = Int.(MPI.Allgather(nmembers_rank, b.comm))

function Population(backend, samplers::AbstractVector, systems)
    if systems !== nothing
        length(systems) == length(samplers) || throw(ArgumentError(
            "got $(length(samplers)) samplers but $(length(systems)) systems"))
    end
    member_bounds = pushfirst!(cumsum(_rank_counts(backend, length(samplers))), 0)
    n = last(member_bounds)
    smps = collect(samplers)
    sys = systems === nothing ? nothing : collect(systems)
    return Population{typeof(backend),eltype(smps),typeof(sys)}(
        backend, smps, sys, member_bounds, collect(1:n), 0,
        zeros(Int, max(n - 1, 0)), zeros(Int, max(n - 1, 0)))
end

Population(backend, samplers::AbstractVector) = Population(backend, samplers, nothing)

Population(backend, sampler::AbstractSampler, system) = Population(backend, [sampler], [system])
Population(backend, sampler::AbstractSampler) = Population(backend, [sampler], nothing)

function Population(f, backend, n::Integer)
    built = [f(i) for i in distribute(n, backend)]
    first(built) isa Tuple || return Population(backend, built)
    return Population(backend, [b[1] for b in built], [b[2] for b in built])
end

"""
    size(pop) -> Int
    size(backend) -> Int

For a [`Population`](@ref) the total member count across ranks; for a backend how many ranks there
are. Independent -- 40 members over 8 threads is normal -- and [`distribute`](@ref) maps one onto
the other.
"""
@inline size(pop::Population) = last(pop.member_bounds)

"""
    rank(pop) -> Int
    rank(backend) -> Int

Zero-based index of this process: the MPI rank, or `0` under Threads. [`members`](@ref) are the
members it owns.
"""
@inline rank(pop::Population) = rank(pop.backend)

"""
    is_root(pop) -> Bool
    is_root(backend) -> Bool

Whether this rank owns reduced results; always `true` under Threads. Guard printing and I/O with
it, or use [`on_root`](@ref).
"""
@inline is_root(pop::Population) = is_root(pop.backend)

"""
    samplers(pop) -> Vector

The **local** samplers, one per [`members`](@ref) index -- not the whole population under MPI.
Index by local position, or let [`with_parallel`](@ref) hand you each with its global index.
"""
@inline samplers(pop::Population) = pop.samplers

"""
    systems(pop)

The **local** systems, aligned with [`samplers`](@ref), or `nothing` if there are none.
"""
@inline systems(pop::Population) = pop.systems

"""
    members(pop) -> UnitRange

The global member indices this rank owns, as [`distribute`](@ref) assigned them.
"""
@inline function members(pop::Population)
    r = rank(pop)
    return (pop.member_bounds[r + 1] + 1):pop.member_bounds[r + 2]
end

"""
    indices(pop) -> Vector{Int}

The schedule permutation: `indices(pop)[i]` is the log-weight member `i` holds. [`exchange!`](@ref)
permutes it, so record it as a sample's label when the measurement belongs to the position.
"""
@inline indices(pop::Population) = pop.indices

# Local storage position of a global member index.
@inline _local(pop::Population, i::Integer) = Int(i) - pop.member_bounds[rank(pop) + 1]

# The rank whose block holds global member `i`.
@inline _rank_at(member_bounds::AbstractVector{Int}, i::Int) =
    searchsortedlast(member_bounds, i - 1) - 1
@inline _rank_of(pop::Population, i::Integer) = _rank_at(pop.member_bounds, Int(i))

"""
    with_parallel(f, pop)
    with_parallel(f, pop; combine)

Run `f` once per locally owned member -- over the available threads under Threads, in a loop under
MPI. Called as `f(i, system, sampler)`, or `f(i, sampler)` without systems. Order is not
guaranteed; use [`Population`](@ref)'s factory form when it must be.

`i` is the member's **global** index, so give your own per-member arrays `size(pop)` entries and
index them with `i` -- the convention [`indices`](@ref) uses and [`gather_to_root`](@ref) requires.
Sizing them by the local count instead is the one real trap: global and local coincide on rank 0,
so it works there and throws a `BoundsError` on every other rank.

`combine` folds the per-member results and reduces them across ranks, so the verdict covers the
whole population -- local flatness is not flatness. Collective, and `f` runs serially there, so
keep expensive work in a plain `with_parallel` and follow it with the combined check. Without
`combine` nothing is collected and nothing communicates.

```julia
with_parallel(pop; combine = &) do i, sys, sampler
    flatness(logweight(sampler)) <= 1 / p
end && break
```
"""
function with_parallel(f, pop::Population{ThreadsBackend}; combine=nothing)
    if combine === nothing
        Threads.@threads for i in members(pop)
            _call_member(f, pop, i)
        end
        return nothing
    end
    return Base.reduce(combine, [_call_member(f, pop, i) for i in members(pop)])
end

function with_parallel(f, pop::Population{<:MPIBackend}; combine=nothing)
    if combine === nothing
        for i in members(pop)
            _call_member(f, pop, i)
        end
        return nothing
    end
    local_value = Base.reduce(combine, [_call_member(f, pop, i) for i in members(pop)])
    return MPI.Allreduce(local_value, combine, pop.backend.comm)
end

# Arity of `f`, picked on the systems type parameter (`Nothing` when there are none). The loose
# bounds cost nothing: each call site still specializes on its concrete `Population`.
@inline function _call_member(f, pop::Population{<:Any,<:Any,Nothing}, i::Integer)
    return f(i, pop.samplers[_local(pop, i)])
end
@inline function _call_member(f, pop::Population, i::Integer)
    k = _local(pop, i)
    return f(i, pop.systems[k], pop.samplers[k])
end

"""
    on_root(f, pop)

Run `f` on the root rank's first member only, at the matching [`with_parallel`](@ref) arity, and
return its value -- `nothing` elsewhere. Nothing communicates: this is the guard for printing and
I/O.
"""
function on_root(f, pop::Population)
    is_root(pop) || return nothing
    return _call_member(f, pop, first(members(pop)))
end

"""
    reset!(pop)

Reset the exchange permutation, its stage and its per-pair counters; return `pop`. The members'
own samplers and log-weights are untouched.
"""
function reset!(pop::Population)
    pop.stage = 0
    pop.indices .= eachindex(pop.indices)
    fill!(pop.steps, 0)
    fill!(pop.accepted, 0)
    return pop
end
