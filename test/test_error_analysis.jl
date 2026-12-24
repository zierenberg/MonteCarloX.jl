using MonteCarloX
using StatsBase
using Random
using Test

# The textbook delete-1 jackknife, written out independently (and allocating the leave-one-out
# collection the obvious way). `jackknife` implements the delete-mj generalization, which must
# reproduce this exactly whenever all blocks are equally long.
function jackknife_delete1(f, data)
    g = length(data)
    naive = f(data)
    est = [f(data[1:end .!= j]) for j in 1:g]
    mean_est = mean(est)
    estimate = g .* naive .- (g - 1) .* mean_est
    variance = sum(e -> (e .- mean_est) .^ 2, est) .* ((g - 1) / g)
    return (; naive, estimate, stderror = sqrt.(variance))
end

# Equal-length blocks: the general formula must collapse onto delete-1, for scalar and for
# vector-valued statistics alike.
function test_delete1_equivalence()
    pass = true
    data = [[1.0, 2.0, 3.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [1.0, 2.0, 4.0]]

    scalar = jackknife(x -> mean(sum.(x)), data)
    reference = jackknife_delete1(x -> mean(sum.(x)), data)
    pass &= check(scalar.naive ≈ reference.naive, "jackknife: scalar naive matches delete-1\n")
    pass &= check(scalar.estimate ≈ reference.estimate, "jackknife: scalar estimate matches delete-1\n")
    pass &= check(scalar.stderror ≈ reference.stderror, "jackknife: scalar error matches delete-1\n")

    vectorial = jackknife(x -> mean(diff.(x)), data)
    reference = jackknife_delete1(x -> mean(diff.(x)), data)
    pass &= check(length(vectorial.estimate) == 2, "jackknife: vector statistic keeps its shape\n")
    pass &= check(all(vectorial.estimate .≈ reference.estimate), "jackknife: vector estimate matches delete-1\n")
    pass &= check(all(vectorial.stderror .≈ reference.stderror), "jackknife: vector error matches delete-1\n")
    return pass
end

# Unequal blocks: the delete-mj weighting must agree with an equal-block jackknife over the
# same flattened samples, since both estimate the same global mean.
function test_unequal_blocks()
    rng = MersenneTwister(1000)
    nblocks, max_len = 30, 40
    ragged = [randn(rng, rand(rng, 2:max_len)) for _ in 1:nblocks]

    flat = reduce(vcat, ragged)
    # Both sides must cover the *same* samples for their grand means to agree, so the equal
    # blocking is built with `Iterators.partition`, which keeps the trailing short block that
    # `block_samples` deliberately drops.
    equal = collect(Iterators.partition(flat, length(flat) ÷ nblocks))

    grand_mean(x) = sum(sum.(x)) / sum(length.(x))
    from_ragged = jackknife(grand_mean, ragged)
    from_equal = jackknife(grand_mean, equal)

    pass = true
    pass &= check(from_ragged.naive ≈ from_equal.naive, "jackknife: ragged and equal blocks share the mean\n")
    pass &= check(abs(from_ragged.estimate - from_equal.estimate) < 1e-3, "jackknife: delete-mj estimate agrees\n")
    pass &= check(abs(from_ragged.stderror - from_equal.stderror) < 1e-3, "jackknife: delete-mj error agrees\n")
    return pass
end

# A linear statistic is unbiased, so the jackknife must leave it alone and reproduce the
# ordinary standard error of the mean on independent samples.
function test_mean_is_a_fixed_point()
    rng = Xoshiro(7)
    x = randn(rng, 10_000)
    bs = block_samples(x, 100)

    r = jackknife(blocks -> mean(mean(b) for b in blocks), bs)

    pass = true
    pass &= check(r.estimate ≈ r.naive, "jackknife: linear statistic needs no bias correction\n")
    pass &= check(isapprox(r.stderror, sem(x); rtol = 0.05), "jackknife: error of a mean matches sem\n")
    return pass
end

# The point of the jackknife: for a nonlinear statistic the naive value is biased, and the
# correction removes it. E[mean(x)^2] = mu^2 + sigma^2/N, so with mu = 0 the naive value sits
# systematically above zero while the corrected one does not.
function test_bias_correction()
    rng = Xoshiro(11)
    n, reps = 2_000, 200
    naive = zeros(reps)
    corrected = zeros(reps)
    for i in 1:reps
        x = randn(rng, n)
        r = jackknife(blocks -> mean(mean(b) for b in blocks)^2, block_samples(x, 100))
        naive[i] = r.naive
        corrected[i] = r.estimate
    end

    expected_bias = 1 / n                      # sigma^2 / N
    pass = true
    pass &= check(mean(naive) > 0.5 * expected_bias, "jackknife: naive mean^2 is biased high\n")
    pass &= check(abs(mean(corrected)) < 0.3 * expected_bias, "jackknife: correction removes the bias\n")
    return pass
end

# Pre-reduced blocks (one number each) and several observables zipped into one deletable unit.
function test_block_shapes()
    rng = Xoshiro(3)
    x = randn(rng, 4_000)
    y = 2 .* x .+ randn(rng, 4_000)

    per_block = [mean(b) for b in block_samples(x, 100)]
    from_numbers = jackknife(mean, per_block)
    from_vectors = jackknife(blocks -> mean(mean(b) for b in blocks), block_samples(x, 100))

    pass = true
    pass &= check(from_numbers.estimate ≈ from_vectors.estimate,
                  "jackknife: numeric blocks reproduce vector blocks\n")

    paired = collect(zip(block_samples(x, 100), block_samples(y, 100)))
    ratio = jackknife(paired) do blocks
        mean(mean(b) for (_, b) in blocks) / mean(mean(a) for (a, _) in blocks)
    end
    pass &= check(isfinite(ratio.stderror), "jackknife: zipped observables give a finite error\n")
    return pass
end

# Blocks: contiguous views, back-aligned so the dropped remainder is the oldest samples.
function test_block_samples()
    x = collect(1.0:10.0)
    bs = block_samples(x, 3)

    pass = true
    pass &= check(length(bs) == 3, "block_samples: drops the partial block\n")
    pass &= check(all(length.(bs) .== 3), "block_samples: blocks are equally long\n")
    pass &= check(bs[1] == [2.0, 3.0, 4.0] && bs[3] == [8.0, 9.0, 10.0],
                  "block_samples: blocks are contiguous and in order\n")
    pass &= check(last(last(bs)) == last(x),
                  "block_samples: the newest sample is always kept\n")
    pass &= check(reduce(vcat, block_samples(x, 4)) == x[3:10],
                  "block_samples: the remainder comes off the front\n")
    pass &= check(all(b isa SubArray for b in bs), "block_samples: blocks are views\n")
    pass &= check(length(block_samples(x, 1)) == 10, "block_samples: blocksize 1 is one per sample\n")
    return pass
end

# The error of a mean, three ways: sqrt(2 tau) * sem, blocking over blocks, and a
# jackknife of the plain mean. All three must land on the same number.
function test_correlated_error_of_a_mean()
    rng = Xoshiro(5)

    ar = zeros(20_000); ar[1] = randn(rng)        # AR(1), phi = 0.8 -> autocorrelation_time ~ 4.5
    for t in 2:length(ar)
        ar[t] = 0.8 * ar[t-1] + randn(rng)
    end

    τ = autocorrelation_time(ar)
    correlated = sqrt(2τ) * sem(ar)
    pass = true
    pass &= check(correlated > 2 * sem(ar), "mean: correlation widens the naive error bar\n")

    pass &= check(blocking(block_samples(ar, 1)).stderror == sem(ar),
                  "mean: one sample per block is the naive sem\n")
    pass &= check(issorted([blocking(block_samples(ar, k)).stderror for k in (1, 2, 4, 8, 16, 32)]),
                  "mean: blocking error grows while blocks decorrelate\n")

    k = 16 * ceil(Int, τ)
    bs = block_samples(ar, k)
    b = blocking(bs)
    pass &= check(isapprox(b.stderror, correlated; rtol = 0.25),
                  "mean: blocking matches sqrt(2 tau) * sem\n")
    pass &= check(b.estimate ≈ mean(view(ar, (length(ar) - length(bs) * k + 1):length(ar))),
                  "mean: estimate is the mean of the samples the blocks cover\n")

    jk = jackknife(x -> mean(mean, x), bs)
    pass &= check(isapprox(jk.stderror, b.stderror; rtol = 1e-6),
                  "mean: jackknife of the mean reproduces blocking\n")
    pass &= check(jk.estimate ≈ jk.naive, "mean: a mean needs no bias correction\n")
    return pass
end

# Bootstrap and jackknife must agree on a smooth statistic, and the bootstrap must stay usable
# where the jackknife is not: on a median.
function test_bootstrap()
    rng = Xoshiro(13)
    x = randn(rng, 10_000)
    bs = collect(block_samples(x, 100))

    variance(blocks) = (E2 = mean(mean(b .^ 2) for b in blocks);
                        E1 = mean(mean(b) for b in blocks); E2 - E1^2)
    jk = jackknife(variance, bs)
    bt = bootstrap(variance, Xoshiro(99), bs, 2_000)

    pass = true
    pass &= check(bt.naive == jk.naive, "bootstrap: same naive value as the jackknife\n")
    pass &= check(isapprox(bt.stderror, jk.stderror; rtol = 0.2),
                  "bootstrap: error agrees with the jackknife on a smooth statistic\n")
    pass &= check(abs(bt.estimate - 1.0) < 6 * bt.stderror, "bootstrap: variance of N(0,1) is 1\n")
    pass &= check(length(bt.resamples) == 2_000, "bootstrap: returns every resampled value\n")

    med = bootstrap(blocks -> median(reduce(vcat, blocks)), Xoshiro(7), bs, 1_000)
    lo, hi = quantile(med.resamples, (0.025, 0.975))
    pass &= check(lo < 0.0 < hi, "bootstrap: percentile interval brackets the true median\n")

    # Reproducible: the rng is explicit, so the same seed gives the same error bar.
    again = bootstrap(variance, Xoshiro(99), bs, 2_000)
    pass &= check(again.stderror == bt.stderror, "bootstrap: same seed, same error\n")
    return pass
end

# All three estimators answer to the same destructuring, whatever else they carry.
function test_shared_return_contract()
    rng = Xoshiro(21)
    x = randn(rng, 4_000)
    bs = block_samples(x, 100)
    grand_mean(blocks) = mean(mean, blocks)

    results = (blocking(bs),
               jackknife(grand_mean, bs),
               bootstrap(grand_mean, Xoshiro(22), bs, 500))

    pass = true
    for r in results
        pass &= check(haskey(r, :estimate) && haskey(r, :stderror),
                      "contract: estimate and stderror on every estimator\n")
    end
    pass &= check(all(isapprox(r.stderror, first(results).stderror; rtol = 0.15) for r in results),
                  "contract: all three agree on the error of a mean\n")
    pass &= check(!haskey(results[1], :naive), "contract: blocking carries no bias correction\n")
    pass &= check(haskey(results[2], :naive) && haskey(results[3], :naive),
                  "contract: the resampling pair report the uncorrected statistic\n")
    pass &= check(haskey(results[3], :resamples), "contract: bootstrap keeps its resamples\n")
    return pass
end

@testset "Error analysis" begin
    @testset "jackknife reduces to delete-1" begin
        @test test_delete1_equivalence()
    end
    @testset "jackknife with unequal blocks" begin
        @test test_unequal_blocks()
    end
    @testset "jackknife of a mean" begin
        @test test_mean_is_a_fixed_point()
    end
    @testset "jackknife bias correction" begin
        @test test_bias_correction()
    end
    @testset "jackknife block shapes" begin
        @test test_block_shapes()
    end
    @testset "shared return contract" begin
        @test test_shared_return_contract()
    end
    @testset "block_samples" begin
        @test test_block_samples()
    end
    @testset "correlated error of a mean" begin
        @test test_correlated_error_of_a_mean()
    end
    @testset "bootstrap" begin
        @test test_bootstrap()
    end

    @testset "argument checks" begin
        @test_throws ArgumentError jackknife(mean, [1.0])
        @test_throws ArgumentError jackknife(x -> mean(sum.(x)), [[1.0, 2.0], Float64[]])
        @test_throws ArgumentError block_samples(randn(Xoshiro(1), 8), 5)   # leaves 1 block
        @test_throws ArgumentError block_samples(randn(Xoshiro(1), 8), 0)
        @test_throws ArgumentError blocking([[1.0, 2.0], [3.0]])           # unequal blocks
        @test_throws ArgumentError blocking([[1.0, 2.0]])                   # one block
        @test_throws ArgumentError bootstrap(mean, Xoshiro(1), [1.0])
    end
end
