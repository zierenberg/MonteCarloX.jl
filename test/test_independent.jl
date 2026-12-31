using MonteCarloX
using Distributions
using Random
using StatsBase
using Test

struct InvalidProposal <: Function end
(::InvalidProposal)(x) = x < 0.5 ? Inf : 0.0
Random.rand(rng::AbstractRNG, ::InvalidProposal) = rand(rng)

@testset "IndependentSampler" begin

@testset "importance mode" begin
    @testset "weights, estimates and counters" begin
        proposal = Normal(0, 2)
        target = Normal()
        sampler = ImportanceSampling(MersenneTwister(1), proposal => target)
        xs, iw = sample!(sampler, 1000)
        @test length(xs) == length(iw) == steps(sampler) == 1000
        @test iw.logw ≈ reweight(xs, proposal => target).logw
        @test logweight(sampler)(0.0) ≈ logpdf(target, 0.0)
        @test 1 <= ess(iw) <= 1000
        @test mean(xs, weights(iw)) ≈ 0.0 atol=0.15
        xs2, iw2 = sample!(sampler, 10)
        @test length(xs2) == length(iw2) == 10
        @test steps(sampler) == 1010
        reset!(sampler)
        @test steps(sampler) == 0
        @test accepted(sampler) == steps(sampler) == 0   # every proposal is kept
        @test_throws ArgumentError sample!(sampler, 0)
        @test_throws ArgumentError sample!(sampler, -1)
        @test sampler isa AbstractSampler
        @test sampler isa IndependentSampler
        @test IndependentSampler(MersenneTwister(1), proposal => target) isa typeof(sampler)
    end

    @testset "multivariate" begin
        proposal = MvNormal(zeros(2), [2.0 0.0; 0.0 2.0])
        target = MvNormal(zeros(2), [1.0 0.0; 0.0 1.0])
        sampler = ImportanceSampling(MersenneTwister(11), proposal => target)
        xs, iw = sample!(sampler, 100)
        @test length(xs) == length(iw) == 100
        @test all(x -> length(x) == 2, xs)
        @test iw.logw ≈ reweight(xs, proposal => target).logw
    end

    @testset "invalid weights" begin
        proposal = Normal()
        sampler = ImportanceSampling(MersenneTwister(1), proposal => (_ -> -Inf))
        @test_throws ArgumentError sample!(sampler, 10)
        @test_throws ArgumentError sample!(ImportanceSampling(MersenneTwister(1), proposal => (_ -> NaN)), 10)
        @test_throws ArgumentError sample!(ImportanceSampling(MersenneTwister(1), proposal => (_ -> Inf)), 10)
        @test_throws ArgumentError sample!(ImportanceSampling(MersenneTwister(1), InvalidProposal() => (_ -> 0.0)), 10)
    end

    @testset "overflow and underflow" begin
        huge = floatmax(Float64)
        source(x) = iszero(x) ? 0.0 : -huge
        target(x) = iszero(x) ? 0.0 : huge
        overflow = ImportanceSampling(MersenneTwister(1), source => target)
        @test_throws ArgumentError MonteCarloX._sample!(overflow, [0.0, 1.0])
        @test steps(overflow) == 0
        underflow = ImportanceSampling(MersenneTwister(1), target => source)
        _, iw = MonteCarloX._sample!(underflow, [0.0, 1.0])
        @test iw.logw == [0.0, -Inf]
        @test steps(underflow) == 2
    end
end

@testset "rejection mode" begin
    @testset "envelope, acceptance and moments" begin
        proposal = Normal(0, 2)
        target = Normal()
        sampler = RejectionSampling(MersenneTwister(20), proposal => target; logM=log(2))
        @test logweight(sampler)(0.0) ≈ logpdf(target, 0.0)
        xs = sample!(sampler, 100_000)
        @test 0 < length(xs) < steps(sampler) == 100_000
        @test length(xs) == accepted(sampler)
        @test acceptance_rate(sampler) ≈ 0.5 atol=0.01
        @test mean(xs) ≈ 0.0 atol=0.02
        @test std(xs) ≈ 1.0 atol=0.02
        @test sampler isa AbstractSampler
        @test sampler isa IndependentSampler
        @test IndependentSampler(MersenneTwister(20), proposal => target; logM=log(2)) isa typeof(sampler)
    end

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
        too_low = RejectionSampling(MersenneTwister(1), Normal(0, 2) => Normal(); logM=-10.0)
        @test_throws ArgumentError sample!(too_low, 100)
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

@testset "shared surface" begin
    @testset "source => target constructors" begin
        q = Normal(0, 2)
        p = Normal()
        logp(x) = logpdf(p, x)
        for target in (p, logp)   # a Distribution and a bare callable must agree
            sampler = ImportanceSampling(MersenneTwister(12), q => target)
            xs, iw = sample!(sampler, 100)
            @test iw.logw ≈ reweight(xs, q => target).logw
            @test steps(sampler) == accepted(sampler) == 100

            rejection = RejectionSampling(MersenneTwister(12), q => target; logM=log(2))
            ys = sample!(rejection, 100)
            @test steps(rejection) == 100
            @test length(ys) == accepted(rejection)
        end
    end

    @testset "mode aliases agree" begin
        q, p = Normal(0, 2), Normal()
        importance = IndependentSampler(MersenneTwister(21), q => p)
        named_importance = ImportanceSampling(MersenneTwister(21), q => p)
        xs, iw = sample!(importance, 100)
        ys, jw = sample!(named_importance, 100)
        @test xs == ys
        @test iw.logw == jw.logw
        @test accepted(importance) == steps(importance) == 100
        reset!(importance)
        @test steps(importance) == 0

        rejection = IndependentSampler(MersenneTwister(21), q => p; logM=log(2))
        named_rejection = RejectionSampling(MersenneTwister(21), q => p; logM=log(2))
        @test sample!(rejection, 100) == sample!(named_rejection, 100)
        @test accepted(rejection) == accepted(named_rejection)
        reset!(rejection)
        @test steps(rejection) == accepted(rejection) == 0
        @test_throws ArgumentError IndependentSampler(MersenneTwister(1), q => p; logM=Inf)
    end
end

end
