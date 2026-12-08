include(joinpath(@__DIR__, "..", "examples", "integration.jl"))

@testset "Monte Carlo integration example" begin
    @test pi_result.attempts == 100_000
    @test pi_result.estimate ≈ π atol=0.03
    @test oscillating_result.attempts == 100_000
    @test oscillating_result.accepted == length(oscillating_result.samples)
    @test oscillating_result.estimate ≈ 1 + 0.5exp(-9 / 2) atol=0.02
    @test mean(oscillating_result.samples) ≈ 0 atol=0.03
    @test mean(abs2, oscillating_result.samples) ≈
        (1 - 4exp(-9 / 2)) / (1 + 0.5exp(-9 / 2)) atol=0.04
    @test importance_result.estimate ≈ 1 / 3 atol=0.01
    @test wl_pi_result.estimate ≈ π atol=0.04
    @test square_result.estimate ≈ 1 / 3 atol=0.02
    @test exp_result.estimate ≈ exp(1) - 1 atol=0.03
end
