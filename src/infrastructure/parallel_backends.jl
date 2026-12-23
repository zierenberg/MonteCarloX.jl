"""
    Parallel backends for MonteCarloX.

A backend says what RANKS are available, nothing about how much work there is:

- `ThreadsBackend`: shared-memory parallelism via Julia threads (single node).
- `MPIBackend`: distributed-memory parallelism via MPI (multi-node / HPC).

`size(backend)` is therefore how many of them there are -- threads or MPI ranks. How many members a
[`Population`](@ref) holds is its own business, and `distribute` splits them over the ranks.
"""

import Base: size
import LinearAlgebra: rank   # a rank index and a matrix rank are disjoint types, one generic

"""
    ThreadsBackend()

Shared-memory backend over the threads Julia was started with. It carries no member count:
every member lives in this process, so `with_parallel` can spread any number of them over
`Threads.nthreads()`.
"""
struct ThreadsBackend end

@inline rank(::ThreadsBackend) = 0
@inline size(::ThreadsBackend) = Threads.nthreads()
@inline is_root(::ThreadsBackend) = true

"""
    MPIBackend(comm; root=0)
    MPIBackend(; comm=MPI.COMM_WORLD, root=0, required_thread_level=nothing)

MPI-backed parallelism. The keyword constructor initializes MPI on first use.

Parallel sampler variants access `backend.comm` directly for MPI collective
operations (e.g. `MPI.Allreduce!`, `MPI.Bcast!`).
"""
struct MPIBackend{C}
    comm::C
    rank::Int
    size::Int
    root::Int
end

function MPIBackend(comm; root::Int=0)
    return MPIBackend{typeof(comm)}(comm, Int(MPI.Comm_rank(comm)), Int(MPI.Comm_size(comm)), root)
end

function MPIBackend(; comm=MPI.COMM_WORLD, root::Int=0, required_thread_level=nothing)
    if !MPI.Initialized()
        if required_thread_level === nothing
            MPI.Init()
        else
            provided = MPI.Init_thread(required_thread_level)
            provided < required_thread_level && throw(ArgumentError(
                "MPI thread support insufficient: required " *
                "$(required_thread_level), got $(provided)"))
        end
    end
    return MPIBackend(comm; root=root)
end

@inline rank(backend::MPIBackend) = backend.rank
@inline size(backend::MPIBackend) = backend.size
@inline is_root(backend::MPIBackend) = (backend.rank == backend.root)

"""
    init(mode::Symbol; kwargs...)

Initialize and return a parallel backend.

Supported modes:
- `:MPI` / `:mpi` → `MPIBackend`
- `:threads` / `:Threads` → `ThreadsBackend`

Examples:
- `init(:MPI)`
- `init(:threads)`
"""
function init(mode::Symbol; kwargs...)
    m = Symbol(lowercase(String(mode)))
    if m == :mpi
        return MPIBackend(; kwargs...)
    elseif m == :threads
        isempty(kwargs) || throw(ArgumentError(
            "init(:threads) takes no keywords: the thread count comes from Julia (-t) and the " *
            "member count from the Population. Got $(keys((; kwargs...)))."))
        return ThreadsBackend()
    else
        throw(ArgumentError("unknown backend mode $(mode); use :MPI or :threads"))
    end
end

"""
    finalize!(backend)

Tear down the communication layer. Safe to call multiple times.
"""
function finalize!(backend::MPIBackend)
    if MPI.Initialized() && !MPI.Finalized()
        MPI.Barrier(backend.comm)
        MPI.Finalize()
    end
    return nothing
end

finalize!(::ThreadsBackend) = nothing
