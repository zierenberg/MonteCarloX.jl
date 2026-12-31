using MonteCarloX
using Test
using MPI

function test_parallel_backends()
    # ThreadsBackend: a worker count, never a member count
    tb = ThreadsBackend()
    @test rank(tb) == 0
    @test size(tb) == Threads.nthreads()
    @test is_root(tb)

    # MPIBackend
    MPI.Initialized() || MPI.Init()
    mb = MPIBackend(MPI.COMM_WORLD)
    @test rank(mb) == MPI.Comm_rank(MPI.COMM_WORLD)
    @test size(mb) == MPI.Comm_size(MPI.COMM_WORLD)
    @test mb.root == 0
    @test is_root(mb)

    mb_root = MPIBackend(MPI.COMM_WORLD; root=0)
    @test mb_root.root == 0

    # init convenience
    @test init(:MPI) isa MPIBackend
    @test init(:threads) isa ThreadsBackend
    @test_throws ArgumentError init(:unknown_backend)
    # The member count belongs to the Population now, so a thread/member keyword is an error
    # rather than something silently ignored.
    @test_throws ArgumentError init(:threads; nthreads=2)

    # finalize! is safe to call on ThreadsBackend
    @test finalize!(tb) === nothing
end

@testset "Parallel backends" begin
    test_parallel_backends()
end
