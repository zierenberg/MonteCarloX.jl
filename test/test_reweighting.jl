using MonteCarloX
using StatsBase
using Test

# source == target: no reweighting, uniform weights.
function test_reweight_identity()
    args = Float64[1, 2, 3, 4, 5]
    obs = Float64[10, 20, 30, 40, 50]
    src = FunctionLogWeight(x -> -0.5x)

    iw = reweight(args, src => src)
    w = weights(iw)

    @test all(x -> isapprox(x, 1 / length(args)), w)
    @test isapprox(ess(iw), length(args))
    @test isapprox(log_normalization(iw), 0.0; atol = 1e-12)
    @test isapprox(mean(obs, w), sum(obs) / length(obs))
end

# Log-space implementation must match the naive linear computation on well-scaled inputs.
function test_reweight_matches_naive()
    args = Float64[0.3, 1.1, -2.0, 5.0, 0.0]
    obs = Float64[1, 2, 3, 4, 5]
    logp_src(x) = -0.4x
    logp_tgt(x) = -0.7x + 0.2x^2

    g = [logp_tgt(a) - logp_src(a) for a in args]
    wlin = exp.(g)
    exp_lognorm = log(sum(wlin)) - log(length(args))
    exp_ess = sum(wlin)^2 / sum(abs2, wlin)
    wn = wlin ./ sum(wlin)
    exp_mean = sum(obs .* wn)

    iw = reweight(args, logp_src => logp_tgt)   # bare callables → coerced to FunctionLogWeight
    @test isapprox(log_normalization(iw), exp_lognorm)
    @test isapprox(ess(iw), exp_ess)
    @test isapprox(collect(weights(iw)), wn)
    @test isapprox(mean(obs, weights(iw)), exp_mean)
end

# A large additive offset in the target overflows naive exp(g), but log-space is safe and the
# offset cancels everywhere except log_normalization (where it shifts by exactly the offset).
function test_reweight_overflow_safe()
    args = Float64[0.3, 1.1, -2.0, 5.0, 0.0]
    shift = 1000.0

    iw0 = reweight(args, (x -> -0.4x) => (x -> -0.7x))
    iws = reweight(args, (x -> -0.4x) => (x -> -0.7x + shift))

    @test all(isfinite, weights(iws))
    @test isfinite(ess(iws)) && isfinite(log_normalization(iws))
    @test isapprox(collect(weights(iws)), collect(weights(iw0)))
    @test isapprox(ess(iws), ess(iw0))
    @test isapprox(log_normalization(iws), log_normalization(iw0) + shift)
end

# Enumerate all microstates under uniform sampling and reweight to a Boltzmann target:
# mean(E, weights) must equal the exact canonical average Σ E e^{-βE} / Σ e^{-βE}.
function test_reweight_boltzmann_enumeration()
    # 2x2 Ising energy spectrum: degeneracies {-8:2, 0:12, 8:2} (16 microstates).
    energies = Float64[fill(-8.0, 2); fill(0.0, 12); fill(8.0, 2)]
    β = 0.3

    exact_num = sum(E * exp(-β * E) for E in energies)
    exact_den = sum(exp(-β * E) for E in energies)
    exact_mean = exact_num / exact_den

    iw = reweight(energies, (x -> 0.0) => BoltzmannEnsemble(β = β))   # uniform source → canonical target
    @test isapprox(mean(energies, weights(iw)), exact_mean)

    # log_normalization = log(Z_target/Z_source), Z_source = N (uniform, w=1 each).
    exact_lognorm = log(exact_den) - log(length(energies))
    @test isapprox(log_normalization(iw), exact_lognorm)
end

# Default (flat) target strips the source weighting: wᵢ ∝ exp(-logweight(source, argᵢ)).
function test_reweight_flat_default()
    args = Float64[0.3, 1.1, -2.0, 5.0, 0.0]
    source(x) = -0.4x

    iw_default  = reweight(args, source)
    iw_explicit = reweight(args, source => (x -> 0.0))

    @test isapprox(collect(weights(iw_default)), collect(weights(iw_explicit)))

    g = [-source(a) for a in args]
    wn = exp.(g) ./ sum(exp.(g))
    @test isapprox(collect(weights(iw_default)), wn)

    # A nonzero constant leaves the (self-normalized) weights untouched and shifts
    # log_normalization by exactly the constant.
    iwc = reweight(args, source => (x -> 5.0))
    @test isapprox(collect(weights(iwc)), collect(weights(iw_default)))
    @test isapprox(log_normalization(iwc), log_normalization(iw_default) + 5.0)
end

# Binned log-density (log-DOS) → per-bin weights: replaces distribution_from_logdos.
function test_reweight_binned_logdos()
    logdos = BinnedObject(-1:1, 0.0)
    values(logdos) .= log.([1.0, 2.0, 4.0])
    β = 0.5
    E = centers(logdos)
    P = weights(reweight(logdos, -β .* E))

    wlin = exp.(values(logdos) .- β .* E)
    expected = wlin ./ sum(wlin)
    @test isapprox(sum(P), 1.0; atol = 1e-12)
    @test all(isapprox.(P, expected; atol = 1e-12))
    @test isapprox(mean(E, weights(reweight(logdos, -β .* E))), sum(E .* expected); atol = 1e-12)

    # NaN and -Inf mark empty/forbidden bins: zero weight, normalization over the rest.
    masked = BinnedObject(-1:2, 0.0)
    values(masked) .= [0.0, NaN, -Inf, log(3.0)]
    Pm = weights(reweight(masked, zero(centers(masked))))
    @test Pm[2] == 0.0 && Pm[3] == 0.0
    @test isapprox(sum(Pm), 1.0; atol = 1e-12)
    @test isapprox(Pm[1], 0.25; atol = 1e-12) && isapprox(Pm[4], 0.75; atol = 1e-12)

    threw = try
        bad = BinnedObject(0:2, NaN)
        reweight(bad, zeros(3))
        false
    catch err
        err isa ArgumentError
    end
    @test threw

    threw = try
        reweight(logdos, zeros(2))
        false
    catch err
        err isa DimensionMismatch
    end
    @test threw
end

function test_wham_general_sources()
    bins = -1:1
    h1 = BinnedObject(bins, 0.0; boundary=ZeroBoundary())
    h2 = BinnedObject(bins, 0.0; boundary=ZeroBoundary())
    values(h1) .= [10.0, 20.0, 40.0]
    values(h2) .= [10.0, 20.0, 80.0]

    x, log_g = wham([h1, h2], [x -> 0.0, x -> (x == 1 ? log(2.0) : 0.0)])
    expected = log.([1.0, 2.0, 4.0])
    @test x == collect(float.(bins))
    @test isapprox(log_g .- log_g[1], expected .- expected[1]; atol=1e-6)   # :auto stops at tol
    _, log_g_tight = wham([h1, h2], [x -> 0.0, x -> (x == 1 ? log(2.0) : 0.0)]; tol=1e-13)
    @test isapprox(log_g_tight .- log_g_tight[1], expected .- expected[1]; atol=1e-10)

    x_boltzmann, log_g_boltzmann = wham([h1, h2], [BoltzmannEnsemble(β = b) for b in (1.0, 0.5)])
    @test x_boltzmann == x
    @test all(isfinite, log_g_boltzmann)
end

function test_wham_auto_iters()
    # ideal histograms from a known log-density: :auto must recover it to tol accuracy
    bins = 0:19
    log_g = 0.1 .* collect(bins) .^ 2
    kT = [0.5, 1.0, 2.0, 5.0]
    sources = [BoltzmannEnsemble(β = inv(t)) for t in kT]
    hists = map(kT) do t
        h = BinnedObject(bins, 0.0; boundary=ZeroBoundary())
        lnp = log_g .- collect(bins) ./ t
        values(h) .= 1e6 .* exp.(lnp .- MonteCarloX.log_sum(lnp))
        h
    end
    x, lg_auto = wham(hists, sources; n_iters=:auto, tol=1e-12)
    _, lg_ref = wham(hists, sources; n_iters=200_000)
    @test isapprox(lg_auto .- lg_auto[1], log_g .- log_g[1]; atol=1e-6)
    @test isapprox(lg_auto, lg_ref; atol=1e-8)
    @test_throws ArgumentError wham(hists, sources; n_iters=:fast)
    @test_logs (:warn, r"hit max_iters") wham(hists, sources; tol=1e-12, max_iters=3)
end

# Two axes, three sources differing in both parameters: the exact occupancy of cell (E, M) under
# source i is g(E, M) exp(-βᵢE - hᵢM), so WHAM must return log g up to one additive constant.
function test_wham_two_dimensional()
    Es, Ms = 0:4, 0:3
    logg = [0.3 * E^2 - 0.2 * E * M + 0.5 * M for E in Es, M in Ms]
    params = [(0.8, 0.1), (0.4, 0.6), (0.1, 1.2)]
    sources = [LinearLogWeight(:E, -β) + LinearLogWeight(:M, -h) for (β, h) in params]
    hists = map(params) do (β, h)
        lw = [logg[i, j] - β * Es[i] - h * Ms[j] for i in eachindex(Es), j in eachindex(Ms)]
        bo = BinnedObject((Es, Ms), 0.0; boundary = ZeroBoundary())
        values(bo) .= 1e6 .* exp.(lw .- maximum(lw))
        bo
    end

    x, log_g = wham(hists, sources; tol = 1e-12)
    @test length(x) == length(Es) * length(Ms)
    @test first(x) isa NamedTuple{(:E, :M)}
    truth = [logg[findfirst(==(c.E), Es), findfirst(==(c.M), Ms)] for c in x]
    @test isapprox(log_g .- log_g[1], truth .- truth[1]; atol = 1e-8)

    # a source whose observables do not span the axes is rejected, not silently misread
    @test_throws ArgumentError wham(hists, [LinearLogWeight(:E, -β) for (β, _) in params])
end

@testset "Reweighting" begin
    @testset "identity (source == target)" begin
        test_reweight_identity()
    end
    @testset "matches naive linear" begin
        test_reweight_matches_naive()
    end
    @testset "overflow safe" begin
        test_reweight_overflow_safe()
    end
    @testset "boltzmann enumeration" begin
        test_reweight_boltzmann_enumeration()
    end
    @testset "constant ensemble" begin
    end
    @testset "flat default target" begin
        test_reweight_flat_default()
    end
    @testset "binned log-density" begin
        test_reweight_binned_logdos()
    end
    @testset "generalized WHAM" begin
        test_wham_general_sources()
    end
    @testset "WHAM n_iters=:auto" begin
        test_wham_auto_iters()
    end
    @testset "WHAM in two dimensions" begin
        test_wham_two_dimensional()
    end
end

@testset "reweight Pair form (source => target)" begin
    E = [-2.0, 0.0, 1.5, 3.0]
    source, target = BoltzmannEnsemble(β=0.4), BoltzmannEnsemble(β=0.5)
    w = reweight(E, source => target)
    @test w.logw ≈ [logweight(target, e) - logweight(source, e) for e in E]

    # the pair is the only two-ensemble form
    @test_throws MethodError reweight(E, source, target)
end

# WHAM over histograms that cover different slices of one grid -- replica-exchange windows.
# Nothing is padded: outside its window a source is -Inf and its histogram has no bin, so it
# drops out of both sums. This is what replaces hand-rolled window stitching.
@testset "wham over overlapping windows" begin
    spectrum = -20:2:20
    lng(e) = -0.004 * e^2                      # the truth, up to an additive constant
    for (n_wins, overlap) in ((2, 0.5), (3, 0.4), (4, 0.6))
        hists, sources = BinnedObject[], Any[]
        for w in split_domain(spectrum, n_wins, overlap)
            lw = BinnedLogWeight(BinnedObject(w; boundary = NegInfBoundary()))
            for e in w; lw[e] = -lng(e); end   # flat-histogram sampling inside the window
            h = BinnedObject(w)
            for e in w; h[e] = 1000 * exp(lng(e) + logweight(lw, e)); end
            push!(hists, h); push!(sources, lw)
        end
        x, log_g = wham(hists, sources)
        @test length(x) == length(spectrum)    # the union covers the whole spectrum
        truth = lng.(x) .- minimum(lng.(x))
        @test maximum(abs.(log_g .- truth)) < 1e-8
    end

    # a histogram off the shared grid is rejected rather than silently merged: these two
    # interleave (even vs odd), so neither is a contiguous run of the union
    a = BinnedObject(0:2:8)
    b = BinnedObject(1:2:9)
    for e in 0:2:8; a[e] = 1.0; end
    for e in 1:2:9; b[e] = 1.0; end
    @test_throws DimensionMismatch wham([a, b], [x -> 0.0, x -> 0.0])
end
