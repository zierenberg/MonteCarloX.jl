using MonteCarloX
using Random
using StatsBase
using Test

function test_wang_landau_accept_and_reset()
    pass = true

    bins = 0.0:1.0:4.0
    lw = BinnedObject(bins, 0.0)

    # default RNG constructor
    wl_default = MetropolisHastingsSampler(Random.default_rng(), WangLandauEnsemble(lw; logf=log(2.0)))
    pass &= check(wl_default.rng === Random.GLOBAL_RNG, "default RNG is GLOBAL_RNG\n")

    # accept/reject loop with flat weights
    rng = MersenneTwister(42)
    sampler = MetropolisHastingsSampler(rng, WangLandauEnsemble(lw))

    step = 0.1
    function update!(x::Float64, sampler)::Float64
        x_new = x + randn(sampler.rng) * step
        if accept!(sampler, x => x_new)
            return x_new
        else
            return x
        end
    end

    x = 2.0
    for _ in 1:10
        x = update!(x, sampler)
    end

    pass &= check(sampler.accepted >= 0 && sampler.accepted <= 10, "accepted in [0, 10]\n")
    pass &= check(acceptance_rate(sampler) >= 0.0 && acceptance_rate(sampler) <= 1.0, "acceptance rate in [0, 1]\n")

    reset!(sampler)
    pass &= check(sampler.accepted == 0, "accepted reset\n")

    return pass
end

function test_wang_landau_update_mechanics()
    pass = true

    bins = 0.0:1.0:4.0
    lw = BinnedObject(bins, 0.0)
    wl = MetropolisHastingsSampler(MersenneTwister(780), WangLandauEnsemble(lw; logf=log(2.0)))

    # accept! decrements logweight by logf
    x = 1.2
    w0 = lw[x]
    pass &= check(accept!(wl, x => x) == true, "self-move accepted\n")
    pass &= check(lw[x] == w0 - gain(logweight(wl)), "weight updated by logf\n")

    # update! halves logf
    logf0 = gain(logweight(wl))
    pass &= check(adapt!(logweight(wl)) === nothing, "adapt! returns nothing\n")
    pass &= check(gain(logweight(wl)) == 0.5 * logf0, "gain is halved\n")
    pass &= check(gain(logweight(wl)) == 0.5 * logf0, "logf halved\n")
    pass &= check(minimum(values(logweight(wl))) == 0.0, "logweight normalized\n")
    pass &= check(values(logweight(wl))[1] == 0.0, "unvisited logweight unchanged\n")

    return pass
end

@testset "Wang-Landau" begin
    @testset "accept and reset" begin
        @test test_wang_landau_accept_and_reset()
    end
    @testset "update mechanics" begin
        @test test_wang_landau_update_mechanics()
    end
    @testset "gain API" begin
        wl = WangLandauEnsemble(:x, 0.0:1.0:4.0; logf=2.0, power=0.25)
        sampler = MetropolisSampler(MersenneTwister(42), wl + BoltzmannEnsemble(:E; β=1.0))
        @test gain(wl) == 2.0
        @test gain(logweight(sampler, :x)) == 2.0
        @test set_gain!(logweight(sampler, :x), 4.0) === wl
        @test gain(wl) == 4.0
        record!(wl, 1.0)
        weights = copy(values(wl))
        @test adapt!(logweight(sampler, :x); rebase=false) === nothing
        @test gain(logweight(sampler, :x)) == 1.0
        @test values(wl) == weights
        @test adapt!(wl; gain_factor=0.1, rebase=false) === nothing
        @test gain(wl) == 0.1
        @test gain(logweight(sampler, :x)) == 0.1
        standalone = WangLandauEnsemble(0.0:1.0:4.0; logf=2.0)
        single_alg = MetropolisSampler(MersenneTwister(43), standalone)
        @test set_gain!(logweight(single_alg), 1.0) === standalone
        @test adapt!(logweight(single_alg)) === nothing
        @test gain(logweight(single_alg)) == 0.5
    end
    @testset "SAMC gain" begin
        samc = SAMCEnsemble(0.0:1.0:4.0; t0=2.0, ζ=1.0)
        sampler = MetropolisSampler(MersenneTwister(42), samc)
        @test gain(samc) == gain(logweight(sampler)) == 1.0
        for _ in 1:4
            record!(samc, 1.0)
        end
        @test gain(samc) == gain(logweight(sampler)) == 0.5
        @test values(samc)[2] ≈ -(1 + 1 + 2/3 + 1/2)
        @test_throws ArgumentError adapt!(samc)
        @test_throws ArgumentError adapt!(samc)   # no boundary either way
    end
    @testset "counts, mask and flatness" begin
        wl = WangLandauEnsemble(:E, 0.0:1.0:5.0)
        sampler = MetropolisSampler(MersenneTwister(7), wl)
        for x in (0.5, 0.5, 0.5, 0.5, 1.5, 3.5)
            record!(wl, x)
        end

        h = Histogram(sampler)
        @test h isa StatsBase.Histogram
        @test h.weights == [4.0, 1.0, 0.0, 1.0, 0.0]
        @test h.edges[1] == 0.0:1.0:5.0
        @test h.weights === values(MonteCarloX.histogram(wl))   # a view, not a copy
        @test Histogram(wl).weights == h.weights

        @test sampled(wl) == Bool[1, 1, 0, 1, 0]                    # live, before any reset!
        @test indomain(wl) == trues(5)                              # the target allows every bin
        @test centers(wl)[indomain(wl)] == [0.5, 1.5, 2.5, 3.5, 4.5]
        @test centers(wl)[sampled(wl)] == [0.5, 1.5, 3.5]
        @test domain(wl) == 0.5:1.0:4.5

        # empty bins count: two of the five were never reached
        @test flatness(wl) ≈ 4.0 / (6 / 5)
        @test flatness(wl; criterion = :mean_over_min) == Inf
        @test flatness(wl, 1.0:2.0) ≈ 1.0                            # a domain that was filled
        @test flatness(wl, (1.0, 2.0)) ≈ 1.0                         # a pair works too
        @test flatness(wl, 1.0:2.0) ≈ 1.0                           # also on the log-weight
        @test flatness(Histogram(sampler).weights[sampled(wl)];
                       criterion = :mean_over_min) ≈ 2.0            # expected bins by indexing
        @test_throws ArgumentError flatness(wl, "1 to 4")

        reset!(sampler)
        @test all(iszero, Histogram(sampler).weights)
        @test sampled(wl) == Bool[1, 1, 0, 1, 0]                    # cumulative, survives reset!

        fixed = BinnedLogWeight(wl)
        @test MonteCarloX.obsname(fixed) === :E
        @test values(fixed) == values(wl)
        @test values(fixed) !== values(wl)
        values(wl)[1] = 123.0
        @test values(fixed)[1] != 123.0
    end
    @testset "bins the target forbids" begin
        wl = WangLandauEnsemble(:E, 0.0:1.0:5.0)
        values(wl)[3] = -Inf                                    # no state has this coordinate
        sampler = MetropolisSampler(MersenneTwister(9), wl)
        for x in (0.5, 0.5, 0.5, 0.5, 1.5, 3.5)
            record!(wl, x)
        end
        @test indomain(wl) == Bool[1, 1, 0, 1, 1]
        @test centers(wl)[indomain(wl)] == [0.5, 1.5, 3.5, 4.5]
        @test domain(wl) == 0.5:1.0:4.5                            # full storage grid

        # bin 5 is allowed and empty, so the run is not converged
        @test flatness(wl; criterion = :mean_over_min) == Inf
        values(wl)[5] = -Inf                                    # forbid it too
        @test flatness(wl; criterion = :mean_over_min) ≈ 2.0        # now only allowed bins count
        @test flatness(wl, 0.0:2.0) ≈ 1.6                           # a domain, minus bin 3
        @test_throws ArgumentError flatness(wl, 2.0:2.9)            # no allowed bin in there
    end
    @testset "named observable" begin
        m2 = MulticanonicalEnsemble(:M2, 0.0:1.0:3.0)
        sampler = MetropolisSampler(MersenneTwister(8), BoltzmannEnsemble(:E; β=1.0) + m2)
        record!(m2, 0.5)
        record!(m2, 1.5)
        @test set_values!(m2, x -> -x) === nothing
        @test values(m2) == [-0.5, -1.5, -2.5]
        @test Histogram(sampler, :M2).weights == [1.0, 1.0, 0.0]
        @test sampled(m2) == Bool[1, 1, 0]
        @test flatness(m2) ≈ 1.0 / (2 / 3)                 # the third bin is still empty
        @test flatness(m2, 0.0:1.0) ≈ 1.0                  # the two that were filled
        @test_throws ArgumentError Histogram(sampler)                # which observable?
    end
    @testset "pair recording on composite target" begin
        adaptive = MulticanonicalEnsemble(:E, 0.0:1.0:3.0)
        target = LinearLogWeight(:E, 0.0) + adaptive
        sampler = MetropolisSampler(MersenneTwister(10), target)
        accept!(sampler, 0.5 => 1.5)
        @test sum(Histogram(sampler, :E).weights) == 1
    end
end
