using MonteCarloX
using Distributions
using Random
using StatsBase
using Test

@testset "RejectionSampling" begin
    @testset "all accepted and reset" begin
        q = Uniform()
        alg = RejectionSampling(MersenneTwister(1), q, q; logM=0.0)
        xs = sample!(alg, 1000)
        @test length(xs) == steps(alg) == accepted(alg) == 1000
        @test acceptance_rate(alg) == 1
        reset!(alg)
        @test steps(alg) == accepted(alg) == 0
    end

    @testset "no accepted draws" begin
        alg = RejectionSampling(MersenneTwister(1), Uniform(), _ -> -Inf; logM=0.0)
        @test isempty(sample!(alg, 100))
        @test steps(alg) == 100
        @test accepted(alg) == 0
    end

    @testset "invalid input and envelope" begin
        @test_throws ArgumentError RejectionSampling(MersenneTwister(1), Uniform(), _ -> 0.0; logM=Inf)
        alg = RejectionSampling(MersenneTwister(1), Uniform(), _ -> 0.1; logM=0.0)
        @test_throws ArgumentError sample!(alg, 1)
        @test steps(alg) == 0
        @test_throws ArgumentError sample!(alg, 0)
        @test_throws ArgumentError sample!(alg, -1)
        invalid = RejectionSampling(MersenneTwister(1), Uniform(), _ -> NaN; logM=0.0)
        @test_throws ArgumentError sample!(invalid, 1)
    end

    @testset "hit-or-miss integration" begin
        q = MvNormal(zeros(2), [1.0 0.0; 0.0 1.0])
        target(x) = logpdf(q, x) + ((x[1] > 0 && x[2] > 0) ? 0.0 : -Inf)
        alg = RejectionSampling(MersenneTwister(7), q, target; logM=0.0)
        xs = sample!(alg, 100_000)
        @test length(xs) == accepted(alg)
        @test all(x -> x[1] > 0 && x[2] > 0, xs)
        @test acceptance_rate(alg) ≈ 0.25 atol=0.005
    end
end
