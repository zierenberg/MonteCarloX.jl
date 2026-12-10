# # Monte Carlo integration
#
# The area of the unit disk is both an integral and a rejection-sampling problem:
# the acceptance fraction for a uniform point in `[-1, 1]^2` estimates ``\pi/4``.
#
# Each `Uniform(-1, 1)` has density `1/2`, so their product `q` has density `1/4`
# throughout the square (`logpdf(q, x) = -log(4)`). The disk's unnormalized target
# has weight `1` inside and `0` outside (`logdisk = 0` or `-Inf`).
# Rejection sampling needs `M * q(x) ≥ target(x)`, so we choose `M = 4`:
# every point inside is accepted, and every point outside is rejected.
# Separately, multiplying the acceptance fraction by the square's area, `4`,
# gives the disk area. The envelope `M` and the area happen to have the same value.

using Random, Distributions, StatsBase, MonteCarloX

function estimate_pi(n; seed=1)
    rng = Xoshiro(seed)
    q = product_distribution([Uniform(-1, 1), Uniform(-1, 1)])
    logdisk(x) = sum(abs2, x) <= 1 ? 0.0 : -Inf
    sampler = RejectionSampling(rng, q => logdisk; logM=log(4))
    samples = sample!(sampler, n)
    return (estimate=4 * acceptance_rate(sampler), accepted=length(samples), attempts=steps(sampler))
end

pi_result = estimate_pi(100_000)
pi_result

# A wider Gaussian proposal and a narrower, oscillating unnormalized target:
#
# ```math
# q(x) = \frac{e^{-x^2/8}}{2\sqrt{2\pi}}, \qquad
# f(x) = \frac{e^{-x^2/2}(1 + 0.5\cos(3x))}{\sqrt{2\pi}}.
# ```
#
# At zero, `f(0) = 3q(0)`. Since the Gaussian factor of `f` decays faster and
# `1 + 0.5cos(3x) ≤ 1.5`, the envelope `3q(x) ≥ f(x)` holds for every `x`.
# Thus `M = 3`, and each proposal is accepted with probability `f(x)/(3q(x))`.
# The acceptance rate estimates the integral divided by `M`.

function oscillating_integral(n; seed=6)
    rng = Xoshiro(seed)
    q = Normal(0, 2)
    logf(x) = logpdf(Normal(), x) + log1p(0.5 * cos(3x))
    M = 3.0
    sampler = RejectionSampling(rng, q => logf; logM=log(M))
    samples = sample!(sampler, n)
    return (estimate=M * acceptance_rate(sampler), samples=samples,
            accepted=length(samples), attempts=steps(sampler))
end

oscillating_result = oscillating_integral(100_000)
(estimate=oscillating_result.estimate, exact=1 + 0.5exp(-9 / 2),
 accepted=oscillating_result.accepted)

# Importance sampling estimates an integral from the average of the unnormalized weights.
# Here ``\int_0^1 x^2\,dx = 1/3``, with a uniform proposal.

function importance_integral(n; seed=2)
    rng = Xoshiro(seed)
    logf(x) = x == 0 ? -Inf : 2log(x)
    sampler = ImportanceSampling(rng, Uniform() => logf)
    _, iw = sample!(sampler, n)
    return (estimate=exp(log_normalization(iw)), ess=ess(iw))
end

importance_result = importance_integral(100_000)
importance_result

# Wang–Landau can instead learn the distribution of the *integrand values* `f(x)`.
# The walker proposes a fresh uniform `x`, but accepts according to the adaptive weight
# on `f(x)`. After adaptation, freeze the weight and reweight a separate production chain
# back to the uniform measure. This fixes the unknown normalization without assuming
# that the estimated histogram is exact. The finite schedule below is illustrative,
# not a convergence guarantee; inspect visits and repeat runs for real calculations.
# The reported weight ESS does not account for correlations in the production chain.

function wl_integral(f, bins; seed=3, rounds=10, steps_per_round=20_000,
                     burnin=10_000, production=100_000)
    rng = Xoshiro(seed)
    ensemble = WangLandauEnsemble(bins; boundary=NegInfBoundary())
    mcmc = MetropolisHastingsSampler(rng, ensemble)
    x = rand(rng)
    y = f(x)
    for _ in 1:rounds
        for _ in 1:steps_per_round
            x_new = rand(rng)
            y_new = f(x_new)
            if accept!(mcmc, y => y_new)
                x, y = x_new, y_new
            end
        end
        counts = get_values(MonteCarloX.histogram(ensemble))
        all(>(0), counts) || error("Wang–Landau did not visit every integrand bin")
        update_gain!(ensemble)
        reset!(mcmc)
    end

    # Freeze the learned log-weight: no Wang–Landau visit updates during production.
    frozen = BinnedLogWeight(deepcopy(table(ensemble)))
    mcmc_prod = MetropolisHastingsSampler(rng, frozen)
    values = Float64[]
    sizehint!(values, production)
    for i in 1:(burnin + production)
        x_new = rand(rng)
        y_new = f(x_new)
        if accept!(mcmc_prod, y => y_new)
            x, y = x_new, y_new
        end
        i > burnin && push!(values, y)
    end
    iw = reweight(values, frozen)
    return (estimate=mean(values, weights(iw)), ess=ess(iw),
            acceptance=acceptance_rate(mcmc_prod))
end

# The same method also estimates ``\pi = \int_0^1 4\sqrt{1-x^2}\,dx``. Its
# integrand-value range is `[0, 4]`; the last edge includes the endpoint.

wl_pi_result = wl_integral(x -> 4sqrt(1 - x^2), range(0.0, 4.001; length=21); seed=5)
square_result = wl_integral(x -> x^2, 0.0:0.05:1.0; seed=3)
exp_result = wl_integral(exp, 1.0:((exp(1) - 1) / 20):exp(1); seed=4)
(pi=wl_pi_result, pi_exact=π, square=square_result, square_exact=1 / 3,
 exponential=exp_result, exponential_exact=exp(1) - 1)

# The WL integration approach is discussed by Y. W. Li, T. Wüst, D. P. Landau and
# H. Q. Lin, [Numerical integration using Wang–Landau sampling](https://doi.org/10.1016/j.cpc.2007.06.001).
