# Independent sampling templates

## Direct and importance sampling

When the target is directly sampleable, draw from it and use ordinary sample statistics. If
instead drawing from a proposal, retain every draw and reweight it for the target.

```julia
using Distributions, Random, StatsBase, MonteCarloX

function main()
    rng = Xoshiro(1)
    target = Normal(1.0, 0.7)
    direct_samples = rand(rng, target, 100_000)

    proposal = Normal(0.0, 1.5)
    logp(x) = -x^4 / 4
    alg = ImportanceSampling(rng, proposal => logp)
    proposal_samples, iw = sample!(alg, 100_000)

    return mean(direct_samples), mean(proposal_samples, weights(iw)), ess(iw)
end

main()
```

## Rejection sampling

Rejection sampling returns independent draws from the target. Draw from a normalized proposal
whose scaled density dominates the unnormalized target everywhere.

```julia
using Distributions, Random, StatsBase, MonteCarloX

function main()
    rng = Xoshiro(1)
    q = Normal(0.0, 1.5)
    σ = std(q)
    logp(x) = -x^4 / 4

    # Sup_x (logp(x) - logpdf(q, x)) for this target and proposal.
    logM = log(sqrt(2π) * σ) + 1 / (4σ^4)
    alg = RejectionSampling(rng, q => logp; logM)
    samples = sample!(alg, 100_000) # proposal attempts, not accepted count
    return mean(samples), std(samples), acceptance_rate(alg)
end

main()
```

`logM` must be a global bound, including the tails. A sampled violation raises an error, but
passing this check does not prove that the bound holds everywhere.
