using MonteCarloX
using LogDensityProblems
using Random
using Test

# A LogDensity with `dimension` set bridges to LogDensityProblems (loaded here →
# extension active) and remains usable directly by MonteCarloX's own sampler.
function test_log_density_problems()
    t = FunctionLogWeight(θ -> -0.5 * sum(abs2, θ); dimension = 3)

    @test LogDensityProblems.dimension(t) == 3
    @test isapprox(LogDensityProblems.logdensity(t, [1.0, 0.0, 0.0]), -0.5)
    @test LogDensityProblems.capabilities(typeof(t)) === LogDensityProblems.LogDensityOrder{0}()

    # Without a dimension the bridge refuses with an informative error.
    bare = FunctionLogWeight(θ -> -0.5 * sum(abs2, θ))
    @test try
          LogDensityProblems.dimension(bare); false
          catch e
          e isa ArgumentError
          end

    # An uphill move (toward higher density) is always accepted by the MonteCarloX sampler.
    sampler = MetropolisSampler(Xoshiro(1), t)
    @test accept!(sampler, [3.0, 0.0, 0.0] => [0.0, 0.0, 0.0])
end

@testset "LogDensityProblems bridge" begin
    test_log_density_problems()
end
