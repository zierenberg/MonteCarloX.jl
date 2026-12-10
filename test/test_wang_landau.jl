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
    pass &= check(lw[x] == w0 - gain(wl), "weight updated by logf\n")

    # update! halves logf
    logf0 = gain(wl)
    pass &= check(update_gain!(wl) == 0.5 * logf0, "update returns new gain\n")
    pass &= check(gain(wl) == 0.5 * logf0, "logf halved\n")
    pass &= check(minimum(get_values(logweight(wl))) == 0.0, "logweight normalized\n")
    pass &= check(get_values(logweight(wl))[1] == 0.0, "unvisited logweight unchanged\n")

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
        @test gain(sampler, :x) == 2.0
        @test_throws ArgumentError gain(sampler)
        @test set_gain!(sampler, :x, 4.0) === wl
        @test gain(wl) == 4.0
        record!(wl, 1.0)
        weights = copy(get_values(wl))
        @test update_gain!(sampler, :x; rebase=false) == 1.0
        @test get_values(wl) == weights
        @test update_gain!(wl; power=0.1, rebase=false) == 0.1
        @test gain(sampler, :x) == 0.1
        @test_throws ArgumentError update_logweight!(wl)

        standalone = WangLandauEnsemble(0.0:1.0:4.0; logf=2.0)
        single_alg = MetropolisSampler(MersenneTwister(43), standalone)
        @test set_gain!(single_alg, 1.0) === standalone
        @test update_gain!(single_alg) == 0.5
    end
    @testset "SAMC gain" begin
        samc = SAMCEnsemble(0.0:1.0:4.0; t0=2.0, ζ=1.0)
        sampler = MetropolisSampler(MersenneTwister(42), samc)
        @test gain(samc) == gain(sampler) == 1.0
        for _ in 1:4
            record!(samc, 1.0)
        end
        @test gain(samc) == gain(sampler) == 0.5
        @test get_values(samc)[2] ≈ -(1 + 1 + 2/3 + 1/2)
        @test_throws ArgumentError update_gain!(samc)
    end
end
