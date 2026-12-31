using MonteCarloX
using Test
using StatsBase: coef

struct BadEnsemble <: AbstractLogWeight end

function test_abstract_ensemble_constructor()
    ens = BadEnsemble()
    @test logweight(ens) === ens

    threw = try; logweight(ens, 1.0); false; catch err; err isa MethodError; end
    @test threw

    threw = try; adapt!(ens); false; catch err; err isa ArgumentError; end
    @test threw

    # check default implementations of isadaptive and record!
    @test MonteCarloX.isadaptive(ens) == false
    @test MonteCarloX.record!(ens, 1.0) === nothing
end

function test_boltzmann_ensemble_constructor()
    ens1 = BoltzmannEnsemble(beta=2.0)
    @test -coef(ens1) == 2.0

    ens2 = BoltzmannEnsemble(β=3.0)
    @test -coef(ens2) == 3.0

    ens3 = BoltzmannEnsemble(T=1.0)
    @test isapprox(-coef(ens3), 1.0)

    # error: both beta and beta
    threw = try; BoltzmannEnsemble(beta=2.0, β=3.0); false
    catch err; err isa ArgumentError && contains(err.msg, "specify only one of"); end
    @test threw

    threw = try; BoltzmannEnsemble(beta=2.0, T=1.0); false
    catch err; err isa ArgumentError && contains(err.msg, "specify exactly one"); end
    @test threw

    threw = try; BoltzmannEnsemble(β=2.0, T=1.0); false
    catch err; err isa ArgumentError && contains(err.msg, "specify exactly one"); end
    @test threw

    threw = try; BoltzmannEnsemble(); false
    catch err; err isa ArgumentError && contains(err.msg, "specify exactly one"); end
    @test threw

    # logweight methods
    lw = logweight(ens1)
    @test lw(1.0) == -2.0
    @test lw([1.0, 2.0, 3.0]) == -12.0

    # CanonicalEnsemble is the same constructor under its thermodynamic name
    @test MonteCarloX.CanonicalEnsemble(beta=2.0) === ens1
    @test MonteCarloX.CanonicalEnsemble(:M; T=0.5) === BoltzmannEnsemble(:M; T=0.5)
    threw = try; MonteCarloX.CanonicalEnsemble(β=2.0, T=1.0); false
    catch err; err isa ArgumentError && contains(err.msg, "specify exactly one"); end
    @test threw

    # both names infer concretely, keyword sentinels notwithstanding
    @test @inferred(BoltzmannEnsemble(β=2.0)) === ens1
    @test @inferred(MonteCarloX.CanonicalEnsemble(β=2.0)) === ens1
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
end

# The shell is only usable through the endpoint form, and only from inside: with `old` outside,
# both ends give -Inf, the ratio is NaN, and every proposal is rejected forever.
function test_microcanonical_sampling()
    energy(p) = (p[1]^2 + p[2]^2) / 2
    E0, halfwidth = 2.0, 0.2
    shell = MicrocanonicalEnsemble(center=E0, halfwidth=halfwidth)

    mcmc = MetropolisSampler(Xoshiro(42), shell)
    @test_throws ArgumentError accept!(mcmc, 0.1)        # a box is not linear

    rng = Xoshiro(7)
    p = [sqrt(2 * E0), 0.0]
    inside = true
    for _ in 1:2_000
        q = p .+ 0.3 .* randn(rng, 2)
        accept!(mcmc, energy(p) => energy(q)) && (p = q)
        inside &= MonteCarloX.isinside(shell, energy(p))
    end
    @test inside                                         # never leaves the shell
    @test 0.1 < acceptance_rate(mcmc) < 0.6

    # started outside: both endpoints forbidden, so the ratio is NaN and the move is refused
    # loudly rather than rejected forever in silence
    outside = MetropolisSampler(Xoshiro(42), shell)
    far = [10.0, 0.0]
    err = try; accept!(outside, energy(far) => energy(far .+ 0.3)); nothing; catch e; e; end
    @test err isa ArgumentError
    @test occursin("NaN", err.msg)
    @test steps(outside) == 0                            # refused before any counter moved

    # a move from outside back into the shell is still well defined, and taken
    @test accept!(outside, energy(far) => E0)
end

function test_multicanonical_ensemble_constructor()
    bins = 0.0:1.0:4.0
    ens1 = MulticanonicalEnsemble(bins)
    @test all(iszero, values(ens1))
    @test MonteCarloX.histogram(ens1) isa BinnedObject
    @test all(iszero, values(MonteCarloX.histogram(ens1)))

    lw = BinnedObject(bins, 0.0)
    hist = BinnedObject(bins, 0.0)
    ens2 = AdaptiveLogWeight(:E, lw, hist, MonteCarloX.Multicanonical(length(values(lw))))
    @test values(ens2) === values(lw)
    @test MonteCarloX.histogram(ens2) === hist

    ens3 = MulticanonicalEnsemble(bins; init=-1.0)
    @test MonteCarloX.isadaptive(ens3)
    @test values(ens3) isa AbstractArray
    @test all(w -> isapprox(w, -1.0), values(logweight(ens3)))

    # mismatched domains
    other_lw = BinnedObject(0.0:1.0:5.0, 0.0)
    threw = try; AdaptiveLogWeight(:E, lw, other_lw,
                                   MonteCarloX.Multicanonical(length(values(lw)))); false
    catch err; err isa ArgumentError; end
    @test threw

    # logweight methods
    ens = MulticanonicalEnsemble(bins, init=-2.0)
    @test logweight(ens)(2.0) === logweight(ens, 2.0)
end

function test_wang_landau_ensemble_constructor()
    bins = 0.0:1.0:4.0
    ens1 = WangLandauEnsemble(bins)
    @test all(iszero, values(ens1))
    @test isapprox(gain(ens1), 1.0)

    ens2 = WangLandauEnsemble(bins; logf=0.5)
    @test isapprox(gain(ens2), 0.5)

    ens3 = WangLandauEnsemble(bins)
    @test values(ens3) isa AbstractArray
    @test all(iszero, values(logweight(ens3)))

    ens4 = WangLandauEnsemble(bins; init=-1.0)
    @test all(w -> isapprox(w, -1.0), values(logweight(ens4)))

    ens5 = WangLandauEnsemble(bins; boundary=NegInfBoundary())
    @test isinf(logweight(ens5)(10.0)) && logweight(ens5)(10.0) < 0

    # logweight methods
    ens = WangLandauEnsemble(bins, init=-2.0)
    @test logweight(ens)(2.0) === logweight(ens, 2.0)
end

function test_function_ensemble_constructor()
    f(x) = -x^2
    ens1 = FunctionLogWeight(f)
    @test logweight(ens1, 2.0) == -4.0

    ens2 = FunctionLogWeight(x -> -exp(x))
    @test isapprox(logweight(ens2, 0.0), -1.0)

    lw = logweight(ens1)
    @test lw === ens1
    @test lw(3.0) == -9.0
end

# A parameter given as an integer must not narrow the stored type: re-pointing a sampler at a new
# parameter, as population annealing does every step, is a field assignment and would otherwise fail.
function test_parameter_is_float()
    @test typeof(BoltzmannEnsemble(β = 1)) === typeof(BoltzmannEnsemble(β = 0.9))
    @test typeof(BoltzmannEnsemble(T = 2)) === typeof(BoltzmannEnsemble(T = 2.0))
    sampler = MetropolisSampler(MersenneTwister(5), BoltzmannEnsemble(β = 1))
    sampler.logweight = BoltzmannEnsemble(β = 0.9)
    @test coef(sampler.logweight) == -0.9
end

@testset "Ensemble Constructors" begin
    test_abstract_ensemble_constructor()
    test_boltzmann_ensemble_constructor()
    test_parameter_is_float()
    test_microcanonical_ensemble_constructor()
    test_microcanonical_sampling()
    test_multicanonical_ensemble_constructor()
    test_wang_landau_ensemble_constructor()
    test_function_ensemble_constructor()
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
