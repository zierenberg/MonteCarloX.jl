using MonteCarloX
using Test
using StatsBase: coef

struct BadEnsemble <: AbstractLogWeight end

function test_abstract_ensemble_constructor()
    ens = BadEnsemble()
    pass = true

    pass &= check(logweight(ens) === ens, "logweight(lw) is the log-weight itself\n")

    threw = try; logweight(ens, 1.0); false; catch err; err isa MethodError; end
    pass &= check(threw, "logweight(BadEnsemble, x) is a MethodError\n")

    threw = try; adapt!(ens); false; catch err; err isa ArgumentError; end
    pass &= check(threw, "adapt!(BadEnsemble) is an ArgumentError naming isadaptive\n")

    # check default implementations of isadaptive and record!
    pass &= check(MonteCarloX.isadaptive(ens) == false, "isadaptive(BadEnsemble) returns false\n")
    pass &= check(MonteCarloX.record!(ens, 1.0) === nothing, "record!(BadEnsemble, x) is no-op\n")

    return pass
end

function test_boltzmann_ensemble_constructor()
    pass = true

    ens1 = BoltzmannEnsemble(beta=2.0)
    pass &= check(-coef(ens1) == 2.0, "BoltzmannEnsemble(beta=2.0)\n")

    ens2 = BoltzmannEnsemble(β=3.0)
    pass &= check(-coef(ens2) == 3.0, "BoltzmannEnsemble(beta=3.0)\n")

    ens3 = BoltzmannEnsemble(T=1.0)
    pass &= check(isapprox(-coef(ens3), 1.0), "BoltzmannEnsemble(T=1.0)\n")

    # error: both beta and beta
    threw = try; BoltzmannEnsemble(beta=2.0, β=3.0); false
    catch err; err isa ArgumentError && contains(err.msg, "specify only one of"); end
    pass &= check(threw, "error: both beta and beta\n")

    threw = try; BoltzmannEnsemble(beta=2.0, T=1.0); false
    catch err; err isa ArgumentError && contains(err.msg, "specify exactly one"); end
    pass &= check(threw, "error: beta and T\n")

    threw = try; BoltzmannEnsemble(β=2.0, T=1.0); false
    catch err; err isa ArgumentError && contains(err.msg, "specify exactly one"); end
    pass &= check(threw, "error: beta and T\n")

    threw = try; BoltzmannEnsemble(); false
    catch err; err isa ArgumentError && contains(err.msg, "specify exactly one"); end
    pass &= check(threw, "error: no arguments\n")

    # logweight methods
    lw = logweight(ens1)
    pass &= check(lw(1.0) == -2.0, "logweight scalar\n")
    pass &= check(lw([1.0, 2.0, 3.0]) == -12.0, "logweight vector\n")

    # CanonicalEnsemble is the same constructor under its thermodynamic name
    pass &= check(MonteCarloX.CanonicalEnsemble(beta=2.0) === ens1,
                  "CanonicalEnsemble(beta=2.0) === BoltzmannEnsemble(beta=2.0)\n")
    pass &= check(MonteCarloX.CanonicalEnsemble(:M; T=0.5) === BoltzmannEnsemble(:M; T=0.5),
                  "CanonicalEnsemble forwards observable and T\n")
    threw = try; MonteCarloX.CanonicalEnsemble(β=2.0, T=1.0); false
    catch err; err isa ArgumentError && contains(err.msg, "specify exactly one"); end
    pass &= check(threw, "CanonicalEnsemble validates keywords like BoltzmannEnsemble\n")

    # both names infer concretely, keyword sentinels notwithstanding
    pass &= check(@inferred(BoltzmannEnsemble(β=2.0)) === ens1, "BoltzmannEnsemble is inferable\n")
    pass &= check(@inferred(MonteCarloX.CanonicalEnsemble(β=2.0)) === ens1,
                  "CanonicalEnsemble is inferable\n")

    return pass
end

function test_microcanonical_ensemble_constructor()
    shell = MicrocanonicalEnsemble(center=0.0, halfwidth=2.0)
    @test MonteCarloX.observables(shell) == (:E,)
    @test logweight(shell, 1.0) == 0.0
    @test logweight(shell, 3.0) == -Inf

    magnetic = MicrocanonicalEnsemble(:M; center=0.0, halfwidth=2.0)
    @test MonteCarloX.observables(magnetic) == (:M,)
    @test logweight(magnetic, 2.0) == 0.0
    @test logweight(magnetic, 2.1) == -Inf

    exact = MicrocanonicalEnsemble(:E; center=12)
    @test exact === MonteCarloX.BoxLogWeight(:E, 12, 12)
    @test exact isa MonteCarloX.BoxLogWeight{:E,Int}
    @test logweight(exact, 12) == 0.0
    @test logweight(exact, 11) == -Inf
    @test logweight(exact, 13) == -Inf

    @test_throws UndefKeywordError MicrocanonicalEnsemble(E=0.0, ΔE=2.0)
    @test_throws UndefKeywordError MicrocanonicalEnsemble()
    return true
end

function test_multicanonical_ensemble_constructor()
    pass = true

    bins = 0.0:1.0:4.0
    ens1 = MulticanonicalEnsemble(bins)
    pass &= check(all(iszero, values(ens1)), "from bins\n")
    pass &= check(MonteCarloX.histogram(ens1) isa BinnedObject, "histogram created\n")
    pass &= check(all(iszero, values(MonteCarloX.histogram(ens1))), "histogram zeroed\n")

    lw = BinnedObject(bins, 0.0)
    hist = BinnedObject(bins, 0.0)
    ens2 = AdaptiveLogWeight(:E, lw, hist, MonteCarloX.Multicanonical(length(values(lw))))
    pass &= check(values(ens2) === values(lw), "AdaptiveLogWeight takes a given logweight\n")
    pass &= check(MonteCarloX.histogram(ens2) === hist, "AdaptiveLogWeight takes a given histogram\n")

    ens3 = MulticanonicalEnsemble(bins; init=-1.0)
    pass &= check(MonteCarloX.isadaptive(ens3), "an adaptive log-weight is adaptive\n")
    pass &= check(values(ens3) isa AbstractArray, "from bins\n")
    pass &= check(all(w -> isapprox(w, -1.0), values(logweight(ens3))), "from bins with init\n")

    # mismatched domains
    other_lw = BinnedObject(0.0:1.0:5.0, 0.0)
    threw = try; AdaptiveLogWeight(:E, lw, other_lw,
                                   MonteCarloX.Multicanonical(length(values(lw)))); false
    catch err; err isa AssertionError; end
    pass &= check(threw, "mismatched domains throw\n")

    # logweight methods
    ens = MulticanonicalEnsemble(bins, init=-2.0)
    pass &= check(logweight(ens)(2.0) === logweight(ens, 2.0), "logweight(ens, x) consistent\n")

    return pass
end

function test_wang_landau_ensemble_constructor()
    pass = true

    bins = 0.0:1.0:4.0
    ens1 = WangLandauEnsemble(bins)
    pass &= check(all(iszero, values(ens1)), "from bins\n")
    pass &= check(isapprox(gain(ens1), 1.0), "default logf=1.0\n")

    ens2 = WangLandauEnsemble(bins; logf=0.5)
    pass &= check(isapprox(gain(ens2), 0.5), "custom logf\n")

    ens3 = WangLandauEnsemble(bins)
    pass &= check(values(ens3) isa AbstractArray, "from bins\n")
    pass &= check(all(iszero, values(logweight(ens3))), "logweight zeroed\n")

    ens4 = WangLandauEnsemble(bins; init=-1.0)
    pass &= check(all(w -> isapprox(w, -1.0), values(logweight(ens4))), "from bins with init\n")

    ens5 = WangLandauEnsemble(bins; boundary=NegInfBoundary())
    pass &= check(isinf(logweight(ens5)(10.0)) && logweight(ens5)(10.0) < 0,
                  "from bins with boundary\n")

    # logweight methods
    ens = WangLandauEnsemble(bins, init=-2.0)
    pass &= check(logweight(ens)(2.0) === logweight(ens, 2.0), "logweight(ens, x) consistent\n")

    return pass
end

function test_function_ensemble_constructor()
    pass = true

    f(x) = -x^2
    ens1 = FunctionLogWeight(f)
    pass &= check(logweight(ens1, 2.0) == -4.0, "FunctionLogWeight with named function\n")

    ens2 = FunctionLogWeight(x -> -exp(x))
    pass &= check(isapprox(logweight(ens2, 0.0), -1.0), "FunctionLogWeight with lambda\n")

    lw = logweight(ens1)
    pass &= check(lw === ens1, "logweight(lw) is the log-weight itself\n")
    pass &= check(lw(3.0) == -9.0, "log-weight is callable\n")

    return pass
end

@testset "Ensemble Constructors" begin
    @test test_abstract_ensemble_constructor()
    @test test_boltzmann_ensemble_constructor()
    @test test_microcanonical_ensemble_constructor()
    @test test_multicanonical_ensemble_constructor()
    @test test_wang_landau_ensemble_constructor()
    @test test_function_ensemble_constructor()
end

@testset "Grand canonical ensemble" begin
    for (ens, β, μ) in (
        (GrandCanonicalEnsemble(β=0.4, μ=1.5), 0.4, 1.5),
        (GrandCanonicalEnsemble(beta=2.0, mu=-3.0), 2.0, -3.0),
        (GrandCanonicalEnsemble(T=2.0, μ=1.0), 0.5, 1.0),
        (GrandCanonicalEnsemble(β=1000.0, μ=1.0), 1000.0, 1.0),
    )
        @test coef(ens, :E) == -β
        @test coef(ens, :N) == β * μ
    end

    @test_throws ArgumentError GrandCanonicalEnsemble(β=1.0)
    @test_throws ArgumentError GrandCanonicalEnsemble(β=1.0, μ=1.0, mu=1.0)
    @test_throws ArgumentError GrandCanonicalEnsemble(β=1.0, T=1.0, μ=1.0)
    @test_throws MethodError GrandCanonicalEnsemble(β=1.0, μ=1.0, V=2.0)

    β, μ, V, N, ΔE = 0.4, 1.0, 2.0, 3, 1.0
    for (dE, dN, correction) in (
        (ΔE, 1, log(V) - log(N + 1)),
        (-ΔE, -1, log(N + 1) - log(V)),
    )
        sampler = MetropolisSampler(Xoshiro(42), GrandCanonicalEnsemble(; β, μ))
        reference = MetropolisSampler(Xoshiro(42), x -> x)
        expected = -β * dE + β * μ * dN + correction
        @test accept!(sampler, (E=dE, N=dN); correction) ==
              accept_logratio!(reference, expected)
    end
end

@testset "Full-range adaptive log-weight initialization" begin
    for constructor in (MulticanonicalEnsemble, WangLandauEnsemble, SAMCEnsemble)
        ens = constructor(-2.0:0.5:2.0)
        f(x) = -0.4 * x
        @test set_values!(ens, f) === nothing
        @test values(ens) ≈ f.(centers(ens))
        if constructor === MulticanonicalEnsemble
            @test ens.protocol.d_logweight ≈ diff(values(ens))
        end
        @test set_values!(ens, (-1.0, 1.0), x -> x^2) === nothing
        bin_centers = centers(ens)
        expected = [(-1 <= x <= 1) ? x^2 : f(x) for x in bin_centers]
        @test values(ens) ≈ expected
        if constructor === MulticanonicalEnsemble
            @test ens.protocol.d_logweight ≈ diff(expected)
        end
    end

    ens = MulticanonicalEnsemble(-2.0:0.5:2.0)
    set_values!(ens, x -> x^2)
    @test ens.protocol.d_logweight ≈ diff(values(ens))
end
