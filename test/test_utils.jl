using MonteCarloX
import MonteCarloX: logistic
import MonteCarloX: log_sum
using StatsBase
using Test

function test_histogram_set_get()
    list_vals = [i for i = 1:100]
    hist = fit(Histogram, list_vals, 1:10:101)

    # set each bin via a coordinate inside it
    target = [i for i = 1:10]
    for (idx, t) in zip(1:10:100, target)
        hist[idx] = t
    end

    @test all(hist[i] == target[1 + floor(Int, (i - 1) / 10)] for i in 1:100)

    @test ismissing(hist[200])

    threw = try; hist[200] = 3; false; catch; true; end
    @test threw
end

function test_log_sum()
    a = 2.0; b = 3.0
    @test log(exp(a) + exp(b)) == log_sum(a, b)

    a = 5; b = 5
    @test log(exp(a) + exp(b)) == log_sum(a, b)

    a = 5; b = 3.0
    @test log(exp(a) + exp(b)) == log_sum(a, b)

    vals = [1.2, -3.5, 0.7, -10.0]
    @test isapprox(log_sum(vals), log(sum(exp.(vals))); atol=1e-12)

    big_a = BigFloat("1.234567890123456789")
    big_b = BigFloat("1.234567890123456788")
    big_c = log_sum(big_a, big_b)
    @test big_c isa BigFloat
    @test isapprox(big_c, log(exp(big_a) + exp(big_b)); rtol=big(1e-30))
end

function test_logistic()
    @test logistic(0.0) == 0.5
    @test isapprox(logistic(20.0), 1.0; atol=1e-8)
    @test isapprox(logistic(-20.0), 0.0; atol=1e-8)

    x = 3.7
    @test isapprox(logistic(x) + logistic(-x), 1.0; atol=1e-12)
end

@testset "Utils" begin
    @testset "Histogram set/get" begin
        test_histogram_set_get()
    end
    @testset "log_sum" begin
        test_log_sum()
    end
    @testset "logistic" begin
        test_logistic()
    end
end

# log(0 + 0) must be -Inf, and the reduction must not depend on where the -Inf terms sit: a
# log-weight with bounded support contributes -Inf for every coordinate outside it, and a
# leading run of them used to poison the whole sum with NaN.
@testset "log_sum with -Inf terms" begin
    @test MonteCarloX.log_sum(-Inf, -Inf) == -Inf
    @test MonteCarloX.log_sum([-Inf, -Inf]) == -Inf
    @test MonteCarloX.log_sum([-Inf, -Inf, 0.0]) == 0.0
    @test MonteCarloX.log_sum([0.0, -Inf, -Inf]) == 0.0
    @test MonteCarloX.log_sum([-Inf, log(2.0), -Inf, log(3.0)]) ≈ log(5.0)
end
