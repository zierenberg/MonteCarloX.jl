using MonteCarloX
using Distributions
using Random
using StatsBase
using Test

@testset "RejectionSampling" begin
    @testset "all accepted and reset" begin
        q = Uniform()
        sampler = RejectionSampling(MersenneTwister(1), q => q; logM=0.0)
        xs = sample!(sampler, 1000)
        @test length(xs) == steps(sampler) == accepted(sampler) == 1000
        @test acceptance_rate(sampler) == 1
        reset!(sampler)
        @test steps(sampler) == accepted(sampler) == 0
    end

    @testset "no accepted draws" begin
        sampler = RejectionSampling(MersenneTwister(1), Uniform() => (_ -> -Inf); logM=0.0)
        @test isempty(sample!(sampler, 100))
        @test steps(sampler) == 100
        @test accepted(sampler) == 0
    end

    @testset "invalid input and envelope" begin
        @test_throws ArgumentError RejectionSampling(MersenneTwister(1), Uniform() => (_ -> 0.0); logM=Inf)
        sampler = RejectionSampling(MersenneTwister(1), Uniform() => (_ -> 0.1); logM=0.0)
        @test_throws ArgumentError sample!(sampler, 1)
        @test steps(sampler) == 0
        @test_throws ArgumentError sample!(sampler, 0)
        @test_throws ArgumentError sample!(sampler, -1)
        invalid = RejectionSampling(MersenneTwister(1), Uniform() => (_ -> NaN); logM=0.0)
        @test_throws ArgumentError sample!(invalid, 1)
    end

    @testset "hit-or-miss integration" begin
        q = MvNormal(zeros(2), [1.0 0.0; 0.0 1.0])
        target(x) = logpdf(q, x) + ((x[1] > 0 && x[2] > 0) ? 0.0 : -Inf)
        sampler = RejectionSampling(MersenneTwister(7), q => target; logM=0.0)
        xs = sample!(sampler, 100_000)
        @test length(xs) == accepted(sampler)
        @test all(x -> x[1] > 0 && x[2] > 0, xs)
        @test acceptance_rate(sampler) ≈ 0.25 atol=0.005
    end
end
