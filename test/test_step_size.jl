using MonteCarloX
using StatsBase
using Random
using Test

# Adapting the step size during warm-up should drive the acceptance rate to `target`,
# starting from a deliberately far-off step, and still sample the target correctly.
function test_step_size_targets_acceptance()
    rng  = Xoshiro(1)
    sampler  = MetropolisSampler(rng, x -> -x^2 / 2)     # standard normal, up to a constant

    step = AdaptiveStep(8.0; target = 0.4)            # start much too large
    θ    = 0.0
    for _ in 1:20_000                                    # warm-up with adaptation
        θ′  = θ + step_size(step) * randn(rng)
        acc = accept!(sampler, θ => θ′)
        acc && (θ = θ′)
        adapt!(step, acc)
    end

    reset!(sampler)                                          # measure the frozen sampling phase
    samples = Float64[]
    for _ in 1:100_000
        θ′  = θ + step_size(step) * randn(rng)
        acc = accept!(sampler, θ => θ′)
        acc && (θ = θ′)
        push!(samples, θ)
    end

    @test 0.32 < acceptance_rate(sampler) < 0.48
    @test isapprox(mean(samples), 0.0; atol = 0.05)
    @test isapprox(std(samples), 1.0; atol = 0.1)
end

# A vector base keeps its ratios fixed while only the overall magnitude adapts.
function test_step_size_vector_keeps_ratios()
    step = AdaptiveStep([2.0, 0.5]; target = 0.234)
    for _ in 1:100
        adapt!(step, true)                               # drive the magnitude up
    end
    s = step_size(step)
    @test s[1] > 2.0 && s[2] > 0.5
    @test isapprox(s[1] / s[2], 4.0)
end

# reset! restores the initial step and clears the counter.
function test_step_size_reset()
    step = AdaptiveStep(1.0)
    adapt!(step, true); adapt!(step, false)
    reset!(step)
    @test step_size(step) == 1.0
end

# A two-phase (warm-up then sample) random-walk loop with adaptation recovers a 2-D
# standard normal — and drives the acceptance to the target.
function test_two_phase_adaptation()
    rng  = Xoshiro(1)
    sampler  = MetropolisSampler(rng, θ -> -0.5 * sum(abs2, θ))
    step = AdaptiveStep(3.0; target = 0.234)
    θ    = [0.0, 0.0]

    for _ in 1:5_000                                     # warm-up: adapt the step
        θ′       = θ .+ step_size(step) .* randn(rng, 2)
        accepted = accept!(sampler, θ => θ′)
        accepted && (θ = θ′)
        adapt!(step, accepted)
    end
    reset!(sampler)
    Δ = step_size(step)
    S = zeros(2, 40_000)
    for i in 1:40_000                                    # sampling
        θ′ = θ .+ Δ .* randn(rng, 2)
        accept!(sampler, θ => θ′) && (θ = θ′)
        S[:, i] = θ
    end

    @test 0.15 < acceptance_rate(sampler) < 0.35
    @test isapprox(vec(mean(S, dims = 2)), [0.0, 0.0]; atol = 0.05)
    @test all(isapprox.(vec(std(S, dims = 2)), 1.0; atol = 0.1))
end

# A warning is triggered when the step collapses due to unreachable acceptance rate.
function test_step_size_collapse_warning()
    step = AdaptiveStep(1.0; target = 0.5)
    @test_logs (:warn, r"step size has collapsed") begin
        for _ in 1:2_000
            adapt!(step, false)
        end
    end
    @test step.warned && step.logscale < -10.0
end

@testset "AdaptiveStep" begin
    @testset "targets acceptance rate" begin
        test_step_size_targets_acceptance()
    end
    @testset "vector keeps ratios" begin
        test_step_size_vector_keeps_ratios()
    end
    @testset "reset" begin
        test_step_size_reset()
    end
    @testset "two-phase adaptation" begin
        test_two_phase_adaptation()
    end
    @testset "collapse warning" begin
        test_step_size_collapse_warning()
    end
end
