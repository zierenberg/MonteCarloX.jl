using MonteCarloX
using Random
using StatsBase
using StatsBase: normalize, kldivergence, coef
using Distributions
using Test

function test_mcmc_constructors()
    pass = true

    # AcceptSampler engine with a FunctionLogWeight
    rng = MersenneTwister(42)
    logdensity(x) = -0.5 * x^2
    sampler = MetropolisSampler(rng, logdensity)
    pass &= check(sampler.rng === rng, "rng stored\n")
    pass &= check(sampler.logweight === FunctionLogWeight(logdensity), "log-weight stored\n")
    pass &= check(logweight(sampler) isa FunctionLogWeight, "log-weight accessor\n")
    pass &= check(logweight(sampler) === sampler.logweight, "accessor reads the field\n")
    pass &= check(logweight(sampler)(2.0) == logdensity(2.0), "log-weight is callable\n")
    pass &= check(balance(sampler) === MetropolisBalance(), "MetropolisSampler sets Metropolis balance\n")
    pass &= check(MonteCarloX.isadaptive(logweight(sampler)) == false, "no visit recording\n")
    pass &= check(MonteCarloX.record!(logweight(sampler), 1.0) === nothing, "record! is no-op\n")

    # MetropolisSampler convenience constructor with BoltzmannEnsemble
    β = 0.75
    met = MetropolisSampler(MersenneTwister(500), BoltzmannEnsemble(β=β))
    pass &= check(logweight(met) isa LinearLogWeight, "LinearLogWeight created\n")
    pass &= check(balance(met) === MetropolisBalance(), "MetropolisSampler uses Metropolis balance\n")
    pass &= check(met.steps == 0, "Metropolis steps == 0\n")
    pass &= check(met.accepted == 0, "Metropolis accepted == 0\n")

    # GlauberSampler — same engine, Glauber balance
    glauber = GlauberSampler(MersenneTwister(777), BoltzmannEnsemble(β=0.8))
    pass &= check(glauber isa AcceptSampler, "Glauber builds AcceptSampler\n")
    pass &= check(balance(glauber) === GlauberBalance(), "GlauberSampler uses Glauber balance\n")
    pass &= check(glauber.rng isa MersenneTwister, "Glauber rng stored\n")
    pass &= check(glauber.steps == 0, "Glauber steps == 0\n")
    pass &= check(glauber.accepted == 0, "Glauber accepted == 0\n")

    # A GibbsSampler carries no target: the system owns the conditional
    lw = BoltzmannEnsemble(β=0.8)
    gibbs = GibbsSampler(MersenneTwister(778), (s, i) -> heat_bath_logweights(lw, (0.0, -2.0)))
    pass &= check(gibbs isa AbstractMarkovChainSampler, "Gibbs is MCMC (under the umbrella)\n")
    pass &= check(gibbs.rng isa MersenneTwister, "Gibbs rng stored\n")
    pass &= check(gibbs.steps == 0, "Gibbs steps == 0\n")
    threw = try; logweight(gibbs); false; catch err; err isa ArgumentError; end
    pass &= check(threw, "Gibbs has no target to read\n")
    pass &= check(select!(gibbs, nothing, 1) in (1, 2), "Gibbs selects an index\n")

    return pass
end

function test_glauber_acceptance()
    rng = MersenneTwister(777)
    glauber = GlauberSampler(rng, BoltzmannEnsemble(β=0.8))

    # strongly favorable move (large positive logR) should almost always be accepted
    logR = logweight(glauber)(-8.0)      # -β·ΔE with ΔE = -8 ⇒ logR ≈ +6.4
    accepted = 0
    for _ in 1:1_000
        accepted += accept_logratio!(glauber, logR)
    end

    pass = true
    pass &= check(accepted > 990, "favorable moves accepted (>990/1000)\n")
    pass &= check(glauber.steps == 1_000, "steps counted\n")
    pass &= check(0.0 <= acceptance_rate(glauber) <= 1.0, "acceptance rate in [0,1]\n")

    return pass
end

function test_mcmc_1d_gaussian()
    rng = MersenneTwister(42)

    mu = 1.0; sigma = 1.0
    logweight(x) = -0.5 * ((x - mu) / sigma)^2

    sampler = MetropolisSampler(rng, logweight)

    bins = -10.0:0.1:10.0
    measurements = Measurements((timeseries = (x->x), histogram = (x->x) => fit(Histogram, Float64[], bins)), interval=10)

    step = sigma
    function update(x::Float64, sampler::AcceptSampler)::Float64
        x_new = x + randn(sampler.rng) * step
        if accept!(sampler, x => x_new)
            return x_new
        else
            return x
        end
    end

    # thermalization
    x = mu
    for _ in 1:Int(1e3)
        x = update(x, sampler)
    end
    reset!(sampler)

    # production
    for i in 1:Int(1e6)
        x = update(x, sampler)
        measure!(measurements, x, i)
    end

    # verify histogram consistency
    hist_timeseries = fit(Histogram, measurements[:timeseries].data, bins)
    @assert hist_timeseries == measurements[:histogram].data

    hist_measured = normalize(measurements[:histogram].data)
    theoretical_pdf(x) = pdf(Normal(mu, sigma), x)
    kld = kldivergence(hist_measured, theoretical_pdf)

    mean_x = mean(measurements[:timeseries].data)
    std_x = std(measurements[:timeseries].data)
    samples = length(measurements[:timeseries].data)
    expected_mean_error = sigma / sqrt(samples)
    expected_std_error = sigma / sqrt(2 * samples)

    pass = true
    pass &= check(abs(mean_x - mu) < expected_mean_error * 3, "mean within 3-sigma\n")
    pass &= check(abs(std_x - sigma) < expected_std_error * 3, "std within 3-sigma\n")
    pass &= check(acceptance_rate(sampler) > 0.5, "acceptance rate > 0.5\n")
    pass &= check(kld < 0.5, "KL divergence small\n")

    # acceptance tracking and reset
    pass &= check(sampler.steps > 0, "steps counted\n")
    reset!(sampler)
    pass &= check(sampler.steps == 0, "steps reset\n")
    pass &= check(sampler.accepted == 0, "accepted reset\n")
    pass &= check(acceptance_rate(sampler) == 0.0, "acceptance rate reset\n")

    return pass
end

function test_mcmc_2d_gaussian()
    rng = MersenneTwister(100)

    mu = [1.0, 2.0]
    logweight(x) = -0.5 * ((x[1] - mu[1])^2 + (x[2] - mu[2])^2)

    sampler = MetropolisSampler(rng, logweight)

    measurements = Measurements((x = (s -> s[1]), y = (s -> s[2])), interval=1)

    function update(x::Vector{Float64}, sampler::AcceptSampler)::Vector{Float64}
        x_new = x + randn(sampler.rng, length(x))
        if accept!(sampler, x => x_new)
            return x_new
        else
            return x
        end
    end

    x = mu
    for _ in 1:1000
        x = update(x, sampler)
    end
    reset!(sampler)

    samples = 50000
    for i in 1:samples
        x = update(x, sampler)
        measure!(measurements, x, i)
    end

    samples_x = measurements[:x].data
    samples_y = measurements[:y].data
    hist_x = normalize(fit(Histogram, samples_x, -2.0:0.4:5.0, closed=:left))
    hist_y = normalize(fit(Histogram, samples_y, -1.0:0.4:6.0, closed=:left))

    kld_x = kldivergence(hist_x, x -> pdf(Normal(mu[1], 1.0), x))
    kld_y = kldivergence(hist_y, y -> pdf(Normal(mu[2], 1.0), y))

    pass = true
    pass &= check(abs(mean(samples_x) - mu[1]) < 0.1, "mean x correct\n")
    pass &= check(abs(mean(samples_y) - mu[2]) < 0.1, "mean y correct\n")
    pass &= check(acceptance_rate(sampler) > 0.4, "acceptance rate > 0.4\n")
    pass &= check(kld_x < 0.5, "KL divergence x small\n")
    pass &= check(kld_y < 0.5, "KL divergence y small\n")

    return pass
end

function test_metropolis_temperature()
    pass = true

    for β in [0.5, 1.0, 2.0]
        rng = MersenneTwister(300 + Int(β * 100))

        energy(x) = x^2

        sampler = MetropolisSampler(rng, BoltzmannEnsemble(β=β))

        measurements = Measurements((timeseries = (x -> x),), interval=1)

        function update(x::Float64, sampler::AcceptSampler)::Float64
            x_new = x + randn(sampler.rng) * 0.5
            delta_E = energy(x_new) - energy(x)
            # linear fast path: hand the sampler the coordinate difference
            if accept!(sampler, delta_E)
                return x_new
            else
                return x
            end
        end

        x = 0.0
        n_samples = 10000
        for i in 1:n_samples
            x = update(x, sampler)
            measure!(measurements, x, i)
        end

        # at finite temperature, variance sigma^2 = 1/(2*beta)
        samples_data = measurements[:timeseries].data
        est_var = var(samples_data)
        expected_var = 1.0 / (2.0 * β)

        pass &= check(est_var > expected_var * 0.7, "beta=$β: variance not too low\n")
        pass &= check(est_var < expected_var * 1.3, "beta=$β: variance not too high\n")
    end

    return pass
end

function test_mcmc_proposal_invariance()
    logweight(x) = -0.5 * (x - 0.5)^2

    samples = 20000

    # narrow proposal
    rng_a = MersenneTwister(400)
    sampler_a = MetropolisSampler(rng_a, logweight)
    measurements_a = Measurements((timeseries = (x -> x),), interval=1)

    function update_a(x::Float64, sampler::AcceptSampler)::Float64
        x_new = x + randn(sampler.rng) * 0.5
        accept!(sampler, x => x_new) ? x_new : x
    end

    x_a = 0.0
    for i in 1:samples
        x_a = update_a(x_a, sampler_a)
        measure!(measurements_a, x_a, i)
    end

    # wide proposal
    rng_b = MersenneTwister(400)
    sampler_b = MetropolisSampler(rng_b, logweight)
    measurements_b = Measurements((timeseries = (x -> x),), interval=1)

    function update_b(x::Float64, sampler::AcceptSampler)::Float64
        x_new = x + randn(sampler.rng) * 2.0
        accept!(sampler, x => x_new) ? x_new : x
    end

    x_b = 0.0
    for i in 1:samples
        x_b = update_b(x_b, sampler_b)
        measure!(measurements_b, x_b, i)
    end

    samples_a = measurements_a[:timeseries].data
    samples_b = measurements_b[:timeseries].data
    edges = -2.0:0.3:4.0
    hist_a = normalize(fit(Histogram, samples_a, edges, closed=:left))
    hist_b = normalize(fit(Histogram, samples_b, edges, closed=:left))
    theoretical_pdf(x) = pdf(Normal(0.5, 1.0), x)

    kld_a = kldivergence(hist_a, theoretical_pdf)
    kld_b = kldivergence(hist_b, theoretical_pdf)

    pass = true
    pass &= check(abs(mean(samples_a) - 0.5) < 0.1, "narrow: mean correct\n")
    pass &= check(abs(mean(samples_b) - 0.5) < 0.1, "wide: mean correct\n")
    pass &= check(kld_a < 0.5, "narrow: KL divergence small\n")
    pass &= check(kld_b < 0.5, "wide: KL divergence small\n")
    pass &= check(abs(acceptance_rate(sampler_a) - acceptance_rate(sampler_b)) > 0.1, "different acceptance rates\n")

    return pass
end

@testset "Markov Chain Monte Carlo" begin
    @testset "MCMC constructors" begin
        @test test_mcmc_constructors()
    end
    @testset "1D Gaussian" begin
        @test test_mcmc_1d_gaussian()
    end
    @testset "2D Gaussian" begin
        @test test_mcmc_2d_gaussian()
    end
    @testset "proposal invariance" begin
        @test test_mcmc_proposal_invariance()
    end
end

@testset "Metropolis" begin
    @testset "Glauber acceptance" begin
        @test test_glauber_acceptance()
    end
    @testset "temperature effects" begin
        @test test_metropolis_temperature()
    end
end
