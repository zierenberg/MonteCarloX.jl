using MonteCarloX
using Distributions
using Random
using StatsBase
using Test

struct InvalidProposal <: Function end
(::InvalidProposal)(x) = x < 0.5 ? Inf : 0.0
Random.rand(rng::AbstractRNG, ::InvalidProposal) = rand(rng)

@testset "Importance sampling" begin
    proposal = Normal(0, 2)
    target = Normal()
    sampler = ImportanceSampling(MersenneTwister(1), proposal, target)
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
    @test_throws ArgumentError sample!(sampler, 0)
    @test_throws ArgumentError sample!(sampler, -1)
    @test sampler isa AbstractSampler
    @test sampler isa IndependentSampler
    @test IndependentSampler(MersenneTwister(1), proposal => target) isa typeof(sampler)
    @test_throws MethodError accepted(sampler)
end

@testset "Rejection sampling" begin
    proposal = Normal(0, 2)
    target = Normal()
    sampler = RejectionSampling(MersenneTwister(20), proposal, target; logM=log(2))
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

@testset "Invalid importance weights" begin
    proposal = Normal()
    sampler = ImportanceSampling(MersenneTwister(1), proposal, _ -> -Inf)
    @test_throws ArgumentError sample!(sampler, 10)
    @test_throws ArgumentError sample!(ImportanceSampling(MersenneTwister(1), proposal, _ -> NaN), 10)
    @test_throws ArgumentError sample!(ImportanceSampling(MersenneTwister(1), proposal, _ -> Inf), 10)
    @test_throws ArgumentError sample!(ImportanceSampling(MersenneTwister(1), InvalidProposal(), _ -> 0.0), 10)

    huge = floatmax(Float64)
    source(x) = iszero(x) ? 0.0 : -huge
    target(x) = iszero(x) ? 0.0 : huge
    overflow = ImportanceSampling(MersenneTwister(1), source, target)
    @test_throws ArgumentError MonteCarloX._sample!(overflow, [0.0, 1.0])
    @test steps(overflow) == 0
    underflow = ImportanceSampling(MersenneTwister(1), target, source)
    _, iw = MonteCarloX._sample!(underflow, [0.0, 1.0])
    @test iw.logw == [0.0, -Inf]
    @test steps(underflow) == 2
end

@testset "Multivariate importance sampling" begin
    proposal = MvNormal(zeros(2), [2.0 0.0; 0.0 2.0])
    target = MvNormal(zeros(2), [1.0 0.0; 0.0 1.0])
    sampler = ImportanceSampling(MersenneTwister(11), proposal, target)
    xs, iw = sample!(sampler, 100)
    @test length(xs) == length(iw) == 100
    @test all(x -> length(x) == 2, xs)
    @test iw.logw ≈ reweight(xs, proposal => target).logw
end

@testset "Source => target constructors" begin
    q = Normal(0, 2)
    p = Normal()
    logp(x) = logpdf(p, x)
    for target in (p, logp)
        paired = ImportanceSampling(MersenneTwister(12), q => target)
        separate = ImportanceSampling(MersenneTwister(12), q, target)
        xs, iw = sample!(paired, 100)
        ys, jw = sample!(separate, 100)
        @test xs == ys
        @test iw.logw == jw.logw ≈ reweight(xs, q => target).logw
        @test steps(paired) == 100

        paired = RejectionSampling(MersenneTwister(12), q => target; logM=log(2))
        separate = RejectionSampling(MersenneTwister(12), q, target; logM=log(2))
        @test sample!(paired, 100) == sample!(separate, 100)
        @test steps(paired) == 100
        @test accepted(paired) == accepted(separate)
    end
    @test_throws ArgumentError RejectionSampling(MersenneTwister(1), q => p; logM=Inf)
    invalid = RejectionSampling(MersenneTwister(1), q => p; logM=-10.0)
    @test_throws ArgumentError sample!(invalid, 100)
end

@testset "IndependentSampler modes" begin
    q, p = Normal(0, 2), Normal()
    importance = IndependentSampler(MersenneTwister(21), q => p)
    named_importance = ImportanceSampling(MersenneTwister(21), q => p)
    xs, iw = sample!(importance, 100)
    ys, jw = sample!(named_importance, 100)
    @test xs == ys
    @test iw.logw == jw.logw
    @test_throws MethodError accepted(importance)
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
