using MonteCarloX
using Test
using MPI

function test_parallel_backends()
    pass = true

    # ThreadsBackend: a worker count, never a member count
    tb = ThreadsBackend()
    pass &= check(rank(tb) == 0, "ThreadsBackend rank == 0\n")
    pass &= check(size(tb) == Threads.nthreads(), "ThreadsBackend size is the thread count\n")
    pass &= check(is_root(tb), "ThreadsBackend is_root\n")

    # MPIBackend
    MPI.Initialized() || MPI.Init()
    mb = MPIBackend(MPI.COMM_WORLD)
    pass &= check(rank(mb) == MPI.Comm_rank(MPI.COMM_WORLD), "MPIBackend rank\n")
    pass &= check(size(mb) == MPI.Comm_size(MPI.COMM_WORLD), "MPIBackend size\n")
    pass &= check(mb.root == 0, "MPIBackend default root == 0\n")
    pass &= check(is_root(mb), "MPIBackend is_root (single process)\n")

    mb_root = MPIBackend(MPI.COMM_WORLD; root=0)
    pass &= check(mb_root.root == 0, "MPIBackend explicit root\n")

    # init convenience
    pass &= check(init(:MPI) isa MPIBackend, "init(:MPI)\n")
    pass &= check(init(:threads) isa ThreadsBackend, "init(:threads)\n")
    @test_throws ArgumentError init(:unknown_backend)
    # The member count belongs to the Population now, so a thread/member keyword is an error
    # rather than something silently ignored.
    @test_throws ArgumentError init(:threads; nthreads=2)

    # finalize! is safe to call on ThreadsBackend
    pass &= check(finalize!(tb) === nothing, "finalize! ThreadsBackend\n")

    return pass
end

@testset "Parallel backends" begin
    @test test_parallel_backends()
end
