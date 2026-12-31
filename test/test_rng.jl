using MonteCarloX
using Random
using Test

function test_mutable_rng_constructors()
    # MutableRandomNumbers(N) defaults to static
    rng_static = MutableRandomNumbers(100)
    @test rng_static.mode == :static

    # MutableRandomNumbers() defaults to dynamic
    rng_dynamic = MutableRandomNumbers()
    @test rng_dynamic.mode == :dynamic

    # from existing rng with dynamic mode, starts empty
    seed = 1000
    rng = MutableRandomNumbers(MersenneTwister(seed); mode=:dynamic)
    @test rng.mode == :dynamic
    @test length(rng) == 0
    @test rand(rng) == rand(MersenneTwister(seed))
end

function test_mutable_rng_sequences()
    seed = 1000

    # static mode: matches MersenneTwister, throws after exhaustion
    rng_s = MutableRandomNumbers(MersenneTwister(seed), 10)
    rng_ref = MersenneTwister(seed)
    @test all(r1 == r2 for (r1, r2) in zip(rand(rng_s, 10), rand(rng_ref, 10)))

    threw = try; rand(rng_s); false; catch; true; end
    @test threw

    # dynamic mode: matches MersenneTwister, length grows, reset works
    rng_d = MutableRandomNumbers(MersenneTwister(seed), 10, mode=:dynamic)
    rng_ref = MersenneTwister(seed)
    @test all(r1 == r2 for (r1, r2) in zip(rand(rng_d, 20), rand(rng_ref, 20)))
    @test length(rng_d) == 20

    reset!(rng_d)
    @test rng_d.index_current == 0
    @test rand(rng_d) == rng_d[1]

    # randexp matches MersenneTwister
    rng_e = MutableRandomNumbers(MersenneTwister(seed), 10, mode=:dynamic)
    rng_ref = MersenneTwister(seed)
    @test all(r1 == r2 for (r1, r2) in zip(randexp(rng_e, 10), randexp(rng_ref, 10)))
end

function test_mutable_rng_access()
    seed = 1000

    # getindex / setindex!
    rng = MutableRandomNumbers(MersenneTwister(seed), 100)
    idx = 10
    backup = rng[idx]
    @test rng[idx] == backup

    rng[idx] = 0.23
    @test rng[idx] == 0.23

    rng[idx] = 0
    @test rng[idx] == 0.0

    for bad_val in [1.1, 1.0, -0.1]
        threw = try; rng[1] = bad_val; false; catch; true; end
        @test threw
    end

    # rand_inbounds with CloseOpen01 and CloseOpen12
    rng2 = MutableRandomNumbers(MersenneTwister(seed), 2)
    reset!(rng2)
    r01 = MonteCarloX.rand_inbounds(rng2, Random.CloseOpen01())
    @test r01 == rng2[1]

    reset!(rng2)
    r12 = MonteCarloX.rand_inbounds(rng2, Random.CloseOpen12())
    @test r01 == r12 - 1.0
end

@testset "RNG" begin
    @testset "constructors" begin
        test_mutable_rng_constructors()
    end
    @testset "sequences" begin
        test_mutable_rng_sequences()
    end
    @testset "access and manipulation" begin
        test_mutable_rng_access()
    end
end
