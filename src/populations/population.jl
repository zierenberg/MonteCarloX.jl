#### Populations ####
#
# Many chains run together: independent replicas sharing a weight function (parallel
# multicanonical), a ladder exchanging log-weights (parallel tempering), or walkers that get
# resampled (population annealing).
#
# A backend says how many WORKERS there are; a population says how many MEMBERS there are. The
# two are independent -- 40 members over 8 threads, or over 4 ranks -- and `distribute` maps
# the members onto the workers. Under Threads every member lives in this process, so the local
# part is all of them; under MPI each rank owns a contiguous block.

# Balanced contiguous block `r` (0-based) of `n` items over `p` workers: the first `n % p`
# workers take one extra, so the sizes differ by at most one.
@inline function _block(n::Int, p::Int, r::Int)
    q, extra = divrem(n, p)
    lo = r * q + min(r, extra) + 1
    return lo:(lo + q + (r < extra) - 1)
end

# Which worker holds global member `m`, inverting `_block`.
@inline function _owner(n::Int, p::Int, m::Int)
    q, extra = divrem(n, p)
    big = extra * (q + 1)                       # members held by the one-extra workers
    return m <= big ? (m - 1) ÷ (q + 1) : extra + (m - big - 1) ÷ q
end

"""
    distribute(n, backend) -> UnitRange

The global indices of the `n` members this worker owns. Build the local samplers and systems
over this range and the same script serves both backends:

```julia
chains = [MetropolisSampler(Xoshiro(seed + i), BoltzmannEnsemble(β = βs[i]))
          for i in distribute(length(βs), backend)]
```

Threads share memory, so every member is local and the range is `1:n`. Under MPI the members
are split into contiguous blocks, one per rank.
"""
@inline distribute(n::Integer, ::ThreadsBackend) = 1:Int(n)

function distribute(n::Integer, backend::MPIBackend)
    p = size(backend)
    n >= p || throw(ArgumentError(
        "$(n) members over $(p) ranks would leave a rank idle; use at most $(n) ranks"))
    return _block(Int(n), p, rank(backend))
end

"""
    Population(backend, samplers, systems)
    Population(backend, samplers)
    Population(f, backend, n)

A set of chains driven together. `samplers` and `systems` are the **local** part -- one entry
per [`distribute`](@ref) index -- and must have equal length. `size(pop)` is the total member
count across all workers, and [`members`](@ref) the range this one owns.

```julia
n       = length(βs)
chains  = [MetropolisSampler(Xoshiro(seed + i), BoltzmannEnsemble(β = βs[i])) for i in distribute(n, backend)]
systems = [IsingSystem([L, L]) for _ in distribute(n, backend)]
pop     = Population(backend, chains, systems)
```

The factory form builds member `i` from its **global** index, calling `f` once per locally owned
member, in order -- so it is deterministic even under Threads, unlike [`with_parallel`](@ref):

```julia
pop = Population(backend, length(βs)) do i
    (MetropolisSampler(Xoshiro(seed + i), BoltzmannEnsemble(β = βs[i])), IsingSystem([L, L]))
end
```
"""
mutable struct Population{B,A,S}
    backend    :: B
    samplers   :: Vector{A}
    systems    :: S
    members    :: UnitRange{Int}   # global indices this worker owns
    nmembers   :: Int              # total across workers
    indices    :: Vector{Int}      # global: indices[i] is the log-weight member i now holds
    stage      :: Int
    steps      :: Vector{Int}      # per adjacent pair of the ladder
    accepted   :: Vector{Int}
end

# Total members across workers: a sum under MPI, a length under Threads.
@inline _total_members(::ThreadsBackend, nlocal::Int) = nlocal
@inline _total_members(b::MPIBackend, nlocal::Int) = Int(MPI.Allreduce(nlocal, +, b.comm))

function Population(backend, samplers::AbstractVector, systems)
    if systems !== nothing
        length(systems) == length(samplers) || throw(ArgumentError(
            "got $(length(samplers)) samplers but $(length(systems)) systems"))
    end
    n = _total_members(backend, length(samplers))
    mine = distribute(n, backend)
    length(mine) == length(samplers) || throw(ArgumentError(
        "this worker owns $(length(mine)) of $(n) members (distribute), got $(length(samplers)) samplers"))
    smps = collect(samplers)
    sys = systems === nothing ? nothing : collect(systems)
    return Population{typeof(backend),eltype(smps),typeof(sys)}(
        backend, smps, sys, mine, n, collect(1:n), 0, zeros(Int, max(n - 1, 0)), zeros(Int, max(n - 1, 0)))
end

Population(backend, samplers::AbstractVector) = Population(backend, samplers, nothing)

# One member per worker: pass it directly rather than wrapping it in a one-element vector.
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

For a [`Population`](@ref) the total member count across all workers; for a backend the number
of workers (threads or ranks). The two are independent -- 40 members over 8 threads is normal --
and [`distribute`](@ref) maps members onto workers.
"""
@inline size(pop::Population) = pop.nmembers

"""
    rank(pop) -> Int
    rank(backend) -> Int

Zero-based index of this worker: the MPI rank, or `0` under Threads, where every member is
local.
"""
@inline rank(pop::Population) = rank(pop.backend)

"""
    is_root(pop) -> Bool
    is_root(backend) -> Bool

Whether this worker is the one that owns reduced results. Always `true` under Threads. Guard
printing and I/O with it, or use [`on_root`](@ref), which also returns the value.
"""
@inline is_root(pop::Population) = is_root(pop.backend)

"""
    samplers(pop) -> Vector

The **local** samplers, one per [`members`](@ref) index -- not the whole population under MPI.
Index into it with the local position, or let [`with_parallel`](@ref) hand each one to you with
its global index.
"""
@inline samplers(pop::Population) = pop.samplers

"""
    systems(pop)

The **local** systems, aligned with [`samplers`](@ref), or `nothing` for a population built
without them.
"""
@inline systems(pop::Population) = pop.systems

"""
    members(pop) -> UnitRange

The global member indices this worker owns, as [`distribute`](@ref) assigned them.
"""
@inline members(pop::Population) = pop.members

"""
    indices(pop) -> Vector{Int}

The ladder permutation: `indices(pop)[i]` is the log-weight member `i` currently holds.
[`exchange!`](@ref) permutes it, so a measurement that belongs to a ladder position rather than
to a member records this alongside the observable.
"""
@inline indices(pop::Population) = pop.indices

# Local storage position of a global member index.
@inline _local(pop::Population, i::Integer) = i - first(pop.members) + 1

# Which worker owns global member `i`.
@inline _owner(pop::Population, i::Integer) = _owner(pop.nmembers, size(pop.backend), Int(i))

"""
    with_parallel(f, pop)
    with_parallel(f, pop; combine)

Run `f` once per locally owned member, spread over the available threads under Threads and
looped on the local rank under MPI. `f` is called as `f(i, system, sampler)` with `i` the
member's **global** index, or as `f(i, sampler)` when the population carries no systems.

Order is not guaranteed -- use [`Population`](@ref)'s factory form for anything that must be
deterministic.

With `combine`, the per-member results are folded with that operator and reduced across every
worker, so the answer covers the whole population and not just the local part. A convergence
check needs this: local flatness is not flatness.

```julia
with_parallel(pop; combine = &) do i, sys, sampler
    flatness(logweight(sampler)) <= 1 / p
end && break
```

Collective when `combine` is given: every worker must call it. Without it nothing is collected
and nothing is communicated.
"""
function with_parallel(f, pop::Population{ThreadsBackend}; combine=nothing)
    if combine === nothing
        Threads.@threads for i in members(pop)
            _call_member(f, pop, i)
        end
        return nothing
    end
    idx = collect(members(pop))
    T = Core.Compiler.return_type(_call_member, Tuple{typeof(f),typeof(pop),Int})
    T === Union{} && error("callback is not applicable to the population members")
    out = Vector{T}(undef, length(idx))
    Threads.@threads for k in eachindex(idx)
        out[k] = _call_member(f, pop, idx[k])
    end
    return Base.reduce(combine, out)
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

@inline function _call_member(f, pop::Population{<:Any,<:Any,Nothing}, i::Integer)
    return f(i, pop.samplers[_local(pop, i)])
end
@inline function _call_member(f, pop::Population, i::Integer)
    k = _local(pop, i)
    return f(i, pop.systems[k], pop.samplers[k])
end

"""
    on_root(f, pop)

Run `f` on the root worker's first member only. Called as the matching `with_parallel` arity.
"""
function on_root(f, pop::Population)
    is_root(pop) || return nothing
    return _call_member(f, pop, first(members(pop)))
end

"""
    reset!(pop)

Reset the exchange permutation and its counters. The members' own counters are untouched.
"""
function reset!(pop::Population)
    pop.stage = 0
    pop.indices .= eachindex(pop.indices)
    fill!(pop.steps, 0)
    fill!(pop.accepted, 0)
    return pop
end
