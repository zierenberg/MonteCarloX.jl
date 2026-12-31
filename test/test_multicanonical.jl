using MonteCarloX
using Random
using StatsBase
using Test

function test_multicanonical_accept_and_reset()
    bins = 0.0:1.0:4.0

    # default RNG constructor
    sampler_default = MetropolisSampler(Random.default_rng(), MulticanonicalEnsemble(bins))
    @test sampler_default.rng === Random.GLOBAL_RNG

    # flat weights: acceptance rate should be 1.0
    rng = MersenneTwister(42)
    sampler = MetropolisSampler(rng, MulticanonicalEnsemble(bins))

    step = 0.1
    function update!(x::Float64, sampler::AbstractMarkovChainSampler)::Float64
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
    @test acceptance_rate(sampler) == 1.0

    # accept! records visits in the histogram
    @test sum(values(MonteCarloX.histogram(logweight(sampler)))) == sampler.steps

    # out-of-bounds proposal is forbidden under the default NegInfBoundary
    @test accept!(sampler, 2.0 => 10.0) == false

    # ... and throws under an explicit ErrorBoundary, leaving the chain untouched
    strict = MetropolisSampler(MersenneTwister(42),
                                       MulticanonicalEnsemble(bins; boundary=ErrorBoundary()))
    accept!(strict, 2.0 => 2.5)
    steps_before = strict.steps
    threw = try; accept!(strict, 2.0 => 10.0); false; catch err; err isa BoundsError; end
    @test threw
    @test strict.steps == steps_before

    # reset clears counters and histogram
    reset!(sampler)
    @test sampler.accepted == 0
    @test all(iszero, values(MonteCarloX.histogram(logweight(sampler))))
end

function test_multicanonical_weight_update()
    rng = MersenneTwister(901)
    bins = 0.0:1.0:4.0
    sampler = MetropolisSampler(rng, MulticanonicalEnsemble(bins))

    # in-place weight update from histogram
    w_before = copy(values(logweight(sampler)))
    values(MonteCarloX.histogram(logweight(sampler))) .= [0.2, 0.8, 1.1, 2.5]
    @test adapt!(logweight(sampler)) === nothing

    expected = copy(w_before)
    for i in eachindex(expected)
        h = values(MonteCarloX.histogram(logweight(sampler)))[i]
        if h > 0
            expected[i] -= log(h)
        end
    end
    @test all(isapprox.(values(logweight(sampler)), expected))

    # d_logweight should be synchronized after simple update
    ens = logweight(sampler)
    for k in 1:length(ens.protocol.d_logweight)
        @test ens.protocol.d_logweight[k] ≈ values(logweight(ens))[k+1] - values(logweight(ens))[k]
    end

    # unsupported mode throws
    threw = try; adapt!(logweight(sampler);  mode=:notavail); false; catch err; err isa ArgumentError; end
    @test threw
end

function test_multicanonical_set_logweight()
    bins = 0.0:1.0:6.0
    sampler = MetropolisSampler(Random.default_rng(), MulticanonicalEnsemble(bins))
    # set! on ensemble synchronizes d_logweight
    set_values!(logweight(sampler), (1.0, 4.0), x -> 10.0 + x)
    ens = logweight(sampler)
    for k in 1:length(ens.protocol.d_logweight)
        @test ens.protocol.d_logweight[k] ≈ values(logweight(ens))[k+1] - values(logweight(ens))[k]
    end

    # set! on BinnedObject directly (via logweight accessor) also works
    fill!(values(logweight(sampler)), 0.0)
    @test set_values!(logweight(sampler), (1.0, 4.0), x -> 10.0 + x) === nothing
    expected = [0.0, 11.5, 12.5, 13.5, 0.0, 0.0]
    @test all(isapprox.(values(logweight(sampler)), expected))

    # set! on full range
    set_values!(logweight(sampler), 0.0:1.0:6.0, x -> -x^2)
    bin_centers = centers(MonteCarloX.histogram(logweight(sampler)))
    @test all(isapprox.(values(logweight(sampler)), -bin_centers.^2))

    # out-of-range set! throws
    threw = try; set_values!(logweight(sampler), (100.0, 200.0), x -> x); false; catch err; err isa ArgumentError; end
    @test threw

    # suppressed acceptance via extreme weights
    set_values!(logweight(sampler), (1.0, 6.0), w -> -100.0)
    @test accept!(sampler, 0.0 => 2.0) == false
end

function test_roundtrips()
    # constructor validates x_min < x_max
    threw = try; Roundtrips(5.0, 2.0); false; catch err; err isa ArgumentError; end
    @test threw

    rt = Roundtrips(0.0, 10.0)
    @test rt.count == 0
    @test rt.at_boundary == 0

    # reach min boundary
    record!(rt, -1.0)
    @test rt.at_boundary == -1
    @test rt.count == 0

    # stay in middle — no change
    record!(rt, 5.0)
    @test rt.at_boundary == -1

    # reach max boundary — completes one round trip
    record!(rt, 11.0)
    @test rt.at_boundary == 1
    @test rt.count == 1

    # reach min again — second round trip
    record!(rt, -0.5)
    @test rt.count == 2

    # starting from max without prior min — no roundtrip
    rt2 = Roundtrips(0.0, 10.0)
    record!(rt2, 11.0)
    @test rt2.count == 0
    record!(rt2, -1.0)
    @test rt2.count == 1

    # reset
    reset!(rt)
    @test rt.count == 0
    @test rt.at_boundary == 0
end

function test_flatness()
    # perfectly flat histogram
    bins = 0.0:1.0:4.0
    h = BinnedObject(bins, 0.0)
    values(h) .= [10.0, 10.0, 10.0, 10.0]
    @test flatness(h, (0.0, 4.0)) ≈ 1.0
    @test flatness(h, (0.0, 4.0); criterion=:mean_over_min) ≈ 1.0

    # non-flat histogram
    values(h) .= [1.0, 2.0, 3.0, 4.0]
    f = flatness(h, (0.0, 4.0); criterion=:max_over_mean)
    @test f ≈ 4.0 / 2.5
    f2 = flatness(h, (0.0, 4.0); criterion=:mean_over_min)
    @test f2 ≈ 2.5 / 1.0

    # an empty bin is a bin the walker never reached: it counts, and it counts hard
    values(h) .= [0.0, 5.0, 5.0, 0.0]
    @test flatness(h, (0.0, 4.0)) ≈ 5.0 / 2.5
    @test flatness(h, (0.0, 4.0); criterion=:mean_over_min) == Inf
    # ... and the caller says which bins to expect, by domain or by indexing the counts
    @test flatness(h, (1.0, 2.0)) ≈ 1.0
    @test flatness(values(h)[values(h) .> 0]) ≈ 1.0
    @test flatness(h) == flatness(values(h))

    # all zeros
    values(h) .= [0.0, 0.0, 0.0, 0.0]
    @test flatness(h, (0.0, 4.0)) == Inf
    @test flatness(values(h)) == Inf
    threw = try; flatness(Float64[]); false; catch err; err isa ArgumentError; end
    @test threw

    # sub-domain
    values(h) .= [1.0, 10.0, 10.0, 100.0]
    f_sub = flatness(h, (1.0, 3.0); criterion=:max_over_mean)
    @test f_sub ≈ 1.0

    # unsupported criterion
    threw = try; flatness(h, (0.0, 4.0); criterion=:bad); false; catch err; err isa ArgumentError; end
    @test threw
end

function test_extend()
    # --- discrete binning, :low ---
    bins = 0:1:5  # centers at 0,1,2,3,4,5
    ens = MulticanonicalEnsemble(bins)
    # set! via ensemble to keep d_logweight synchronized
    set_values!(ens, 0:1:5, x -> x >= 3 ? Float64(x - 2) : 0.0)

    extend!(ens, :low; anchor=3, slope=-0.5)
    # lw(3) = 1.0, so lw(x) = 1.0 + (-0.5)*(x - 3) for x <= 3
    lw = values(ens)
    @test lw[1] ≈ 1.0 + (-0.5) * (0.0 - 3.0)
    @test lw[2] ≈ 1.0 + (-0.5) * (1.0 - 3.0)
    @test lw[3] ≈ 1.0 + (-0.5) * (2.0 - 3.0)
    @test lw[4] ≈ 1.0 + (-0.5) * (3.0 - 3.0)
    # bins above anchor untouched
    @test lw[5] ≈ 2.0
    @test lw[6] ≈ 3.0

    # --- discrete binning, :high ---
    ens2 = MulticanonicalEnsemble(bins)
    set_values!(ens2, 0:1:5, x -> x <= 3 ? Float64(x) : 0.0)

    extend!(ens2, :high; anchor=3, slope=0.5)
    # lw(3) = 3.0, so lw(x) = 3.0 + 0.5*(x - 3) for x >= 3
    lw2 = values(ens2)
    @test lw2[1] ≈ 0.0
    @test lw2[4] ≈ 3.0 + 0.5 * (3.0 - 3.0)
    @test lw2[5] ≈ 3.0 + 0.5 * (4.0 - 3.0)
    @test lw2[6] ≈ 3.0 + 0.5 * (5.0 - 3.0)

    # --- continuous binning, :low ---
    bins_c = 0.0:1.0:6.0  # 7 edges -> 6 bins, centers at 0.5, 1.5, 2.5, 3.5, 4.5, 5.5
    ens_c = MulticanonicalEnsemble(bins_c)
    set_values!(ens_c, 0.0:1.0:6.0, x -> x >= 3.5 ? Float64(x - 2.5) : 0.0)

    extend!(ens_c, :low; anchor=3.5, slope=-0.5)
    # lw(3.5) = 1.0, so lw(x) = 1.0 + (-0.5)*(x - 3.5) for x <= 3.5
    lw_c = values(ens_c)
    @test lw_c[1] ≈ 1.0 + (-0.5) * (0.5 - 3.5)
    @test lw_c[2] ≈ 1.0 + (-0.5) * (1.5 - 3.5)
    @test lw_c[3] ≈ 1.0 + (-0.5) * (2.5 - 3.5)
    @test lw_c[4] ≈ 1.0 + (-0.5) * (3.5 - 3.5)
    # upper bins untouched
    @test lw_c[5] ≈ 2.0

    # --- limit keyword, :low ---
    ens_lim = MulticanonicalEnsemble(bins)
    set_values!(ens_lim, 0:1:5, x -> x >= 3 ? Float64(x - 2) : 0.0)
    extend!(ens_lim, :low; anchor=3, slope=-0.5, limit=1)
    lw_lim = values(ens_lim)
    # bins at 0 is beyond limit — untouched
    @test lw_lim[1] ≈ 0.0
    # bins at 1,2,3 are within [limit, anchor]
    @test lw_lim[2] ≈ 1.0 + (-0.5) * (1.0 - 3.0)
    @test lw_lim[3] ≈ 1.0 + (-0.5) * (2.0 - 3.0)
    @test lw_lim[4] ≈ 1.0 + (-0.5) * (3.0 - 3.0)
    # bins above anchor untouched
    @test lw_lim[5] ≈ 2.0

    # --- limit keyword, :high ---
    ens_lim2 = MulticanonicalEnsemble(bins)
    set_values!(ens_lim2, 0:1:5, x -> x <= 3 ? Float64(x) : 0.0)
    extend!(ens_lim2, :high; anchor=3, slope=0.5, limit=4)
    lw_lim2 = values(ens_lim2)
    # bins below anchor untouched
    @test lw_lim2[1] ≈ 0.0
    # bins at 3,4 within [anchor, limit]
    @test lw_lim2[4] ≈ 3.0 + 0.5 * (3.0 - 3.0)
    @test lw_lim2[5] ≈ 3.0 + 0.5 * (4.0 - 3.0)
    # bin at 5 beyond limit — untouched
    @test lw_lim2[6] ≈ 0.0

    # --- invalid direction ---
    threw = try; extend!(ens, :middle; anchor=3, slope=0.0); false; catch err; err isa ArgumentError; end
    @test threw
end

function test_smooth()
    # smooth! modifies d_logweight directly
    bins = 0:1:4  # discrete binning: centers at 0,1,2,3,4; 4 d_logweight entries
    ens = MulticanonicalEnsemble(bins)
    # set logweight: [0, 0, 10, 0, 0] → d_logweight: [0, 10, -10, 0]
    set_values!(ens, 0:1:4, x -> x == 2 ? 10.0 : 0.0)

    smooth!(ens, (0, 4); window=3)
    # d_logweight before: [0, 10, -10, 0]
    # after window=3 smoothing:
    #   k=1: avg of d_lw[1:2] = (0+10)/2 = 5       (clipped at left boundary)
    #   k=2: avg of d_lw[1:3] = (0+10-10)/3 = 0
    #   k=3: avg of d_lw[2:4] = (10-10+0)/3 = 0
    #   k=4: avg of d_lw[3:4] = (-10+0)/2 = -5     (clipped at right boundary)
    @test ens.protocol.d_logweight[1] ≈ 5.0
    @test ens.protocol.d_logweight[2] ≈ 0.0
    @test ens.protocol.d_logweight[3] ≈ 0.0
    @test ens.protocol.d_logweight[4] ≈ -5.0
    # logweight reconstructed from smoothed d_logweight
    @test values(logweight(ens))[1] ≈ 0.0
    @test values(logweight(ens))[2] ≈ 5.0
    @test values(logweight(ens))[3] ≈ 5.0
    @test values(logweight(ens))[4] ≈ 5.0
    @test values(logweight(ens))[5] ≈ 0.0
end

function test_recursive_weight_update()
    bins = 0:1:4  # discrete: centers at 0,1,2,3,4
    ens = MulticanonicalEnsemble(bins)

    # first iteration: uniform-ish histogram
    values(MonteCarloX.histogram(ens)) .= [10.0, 20.0, 30.0, 20.0, 10.0]
    adapt!(ens; mode=:recursive)
    @test all(isfinite.(ens.protocol.log_cumweight))
    w1 = copy(values(logweight(ens)))

    # second iteration: biased histogram (walker stuck at high end)
    values(MonteCarloX.histogram(ens)) .= [0.0, 0.0, 5.0, 50.0, 100.0]
    adapt!(ens; mode=:recursive)
    w2 = copy(values(logweight(ens)))

    # the recursive update should preserve shape in unvisited region better
    # than simple update would.
    @test all(isfinite.(w2))

    # third iteration: now bias the other way
    values(MonteCarloX.histogram(ens)) .= [100.0, 50.0, 5.0, 0.0, 0.0]
    adapt!(ens; mode=:recursive)
    w3 = copy(values(logweight(ens)))
    @test all(isfinite.(w3))

    # verify accumulated precision grows across iterations
    # log_cumweight[1] covers the transition between bins 0-1, sampled in
    # iterations 1 and 3 — should have accumulated more than after iter 1
    @test ens.protocol.log_cumweight[1] > -Inf
end

function test_recursive_weight_correction()
    # verify that the recursive update accounts for sampling weights
    bins = 0:1:2  # 3 bins, 2 transitions
    ens = MulticanonicalEnsemble(bins)

    # set non-trivial initial weights
    set_values!(ens, 0:1:2, x -> Float64(x))
    # logweight = [0, 1, 2], d_logweight = [1, 1]

    # flat histogram under these weights means density of states is NOT flat
    values(MonteCarloX.histogram(ens)) .= [100.0, 100.0, 100.0]
    adapt!(ens; mode=:recursive)

    # with flat histogram and initial d_lw = [1, 1], the measured d_lw_ideal is:
    # d_lw_actual + log(H[k]) - log(H[k+1]) = 1 + 0 = 1 for both transitions
    # so d_lw should not change (the weights are already consistent with flat histogram)
    @test ens.protocol.d_logweight[1] ≈ 1.0
    @test ens.protocol.d_logweight[2] ≈ 1.0
end

# The cumulative mask: what `sampled_range` used to track, derived instead of stored. The
# properties that matter are the same -- it survives `reset!` and only ever grows.
function test_sampled_mask()
    bins = 0:1:10
    rng = MersenneTwister(42)
    sampler = MetropolisSampler(rng, MulticanonicalEnsemble(bins))
    ens = logweight(sampler)
    reached(lw) = centers(lw)[sampled(lw)]       # the replacement for sampled_range

    @test !any(sampled(ens))
    @test isempty(reached(ens))

    accept!(sampler, 3.0 => 3.0)
    accept!(sampler, 3.0 => 7.0)
    @test reached(ens) == [3.0, 7.0]

    # reset! clears the counts but not the mask
    reset!(sampler)
    @test all(iszero, values(MonteCarloX.histogram(ens)))
    @test reached(ens) == [3.0, 7.0]

    # an interior visit adds nothing new to the extremes
    accept!(sampler, 5.0 => 5.0)
    @test reached(ens) == [3.0, 5.0, 7.0]

    accept!(sampler, 5.0 => 1.0)
    @test extrema(reached(ens)) == (1.0, 7.0)
end

function test_extend_after_recursive_precision()
    bins = 0:1:4
    ens = MulticanonicalEnsemble(bins)

    values(MonteCarloX.histogram(ens)) .= [10.0, 20.0, 30.0, 20.0, 10.0]
    adapt!(ens; mode=:recursive)
    @test ens.protocol.log_cumweight[1] > -Inf

    extend!(ens, :low; anchor=3, slope=-0.5)
    @test all(≈(-0.5), ens.protocol.d_logweight[1:3])
end

# Every protocol says what a visit does. A batch protocol declares an explicit no-op; anything
# that declares nothing is a mistake, not a protocol that adapts silently.
struct SilentProtocol <: MonteCarloX.AbstractProtocol end

function test_protocol_onvisit_contract()
    table = BinnedObject(0:3, 0.0)

    # the three in-tree protocols each define it
    @test MonteCarloX.onvisit!(MonteCarloX.Multicanonical(4), table, 1) === nothing
    @test values(table) == zeros(4)                      # batch: a visit changes nothing
    MonteCarloX.onvisit!(MonteCarloX.WangLandau(logf = 1.0), table, 1)
    @test values(table)[2] == -1.0                       # per-visit: the bin is lowered
    MonteCarloX.onvisit!(MonteCarloX.SAMC(t0 = 1.0), table, 2)
    @test values(table)[3] < 0.0

    # a protocol that declares none is an error, naming itself
    err = try; MonteCarloX.onvisit!(SilentProtocol(), table, 1); nothing
          catch e; e; end
    @test err isa ArgumentError
    @test occursin("SilentProtocol", err.msg)
    @test occursin("onvisit!", err.msg)
end

@testset "Multicanonical" begin
    test_protocol_onvisit_contract()
    @testset "accept and reset" begin
        test_multicanonical_accept_and_reset()
    end
    @testset "weight update" begin
        test_multicanonical_weight_update()
    end
    @testset "recursive weight update" begin
        test_recursive_weight_update()
    end
    @testset "recursive weight correction" begin
        test_recursive_weight_correction()
    end
    @testset "set logweight" begin
        test_multicanonical_set_logweight()
    end
    @testset "roundtrips" begin
        test_roundtrips()
    end
    @testset "flatness" begin
        test_flatness()
    end
    @testset "extend" begin
        test_extend()
    end
@testset "smooth" begin
        test_smooth()
    end
    @testset "sampled mask" begin
        test_sampled_mask()
    end
    @testset "extend! after recursive precision" begin
        test_extend_after_recursive_precision()
    end
end
