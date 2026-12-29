using MonteCarloX
using StatsBase
using Random
using Test

# ESS ≈ N for an uncorrelated chain, and far below N for a strongly correlated one.
function test_ess()
    rng = Xoshiro(1)

    iid = randn(rng, 10_000)
    @test ess(iid) > 6_000

    ar = zeros(10_000); ar[1] = randn(rng)          # AR(1), φ=0.8 → τ_int≈4.5, ESS≈N/9
    for t in 2:10_000
        ar[t] = 0.8 * ar[t-1] + randn(rng)
    end
    @test ess(ar) < 3_000
    @test ess(ar) < ess(iid)
end

# R̂ ≈ 1 for chains from the same distribution, > 1 when they disagree.
function test_rhat()
    rng = Xoshiro(1)

    same = [randn(rng, 2_000) for _ in 1:4]
    @test rhat(same) < 1.05

    apart = [randn(rng, 2_000) .+ 5.0 * (m - 1) for m in 1:4]   # different means
    @test rhat(apart) > 1.5
end

@testset "Diagnostics" begin
    @testset "ess (autocorrelation)" begin
        test_ess()
    end
    @testset "rhat (Gelman-Rubin)" begin
        test_rhat()
    end
end
