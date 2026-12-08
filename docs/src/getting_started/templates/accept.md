# Accept/reject chain template

The move proposes a change and applies it only when accepted. A rejected proposal leaves the
state unchanged, so the current state is retained in the chain.

```julia
using Random, StatsBase, MonteCarloX, MCXSpins

sweep!(sys, alg, n = 1) = (for _ in 1:n, _ in 1:length(sys.spins); spin_flip!(sys, alg); end)

function main()
    sys = IsingSystem([16, 16])
    init!(sys, :random; rng = Xoshiro(1))
    alg = MetropolisAlgorithm(Xoshiro(2), BoltzmannEnsemble(β = 0.4))
    obs = Measurements((E = energy, M = magnetization))

    sweep!(sys, alg, 100) # thermalize
    for _ in 1:1_000
        sweep!(sys, alg)
        measure!(obs, sys)
    end
    return mean(data(obs, :E)), acceptance_rate(alg)
end

main()
```

## General target

For a target that is not linear in the changed coordinate, pass the old and proposed values:

```julia
function sample()
    alg = MetropolisHastingsAlgorithm(Xoshiro(1), x -> -0.5x^2)
    x, samples = 0.0, Float64[]

    for _ in 1:10_000
        x_new = x + randn(alg.rng)
        x = accept!(alg, x => x_new) ? x_new : x
        push!(samples, x)
    end
    return mean(samples), std(samples)
end
```
