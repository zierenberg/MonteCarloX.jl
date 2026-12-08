# Adaptive log-weight template

Adaptive log-weights learn a target during a run. The same accept sampler can drive both
multicanonical and Wang–Landau updates; only the adaptation protocol differs.

```julia
using Random, StatsBase, MonteCarloX, MCXSpins

sweep!(sys, alg, n = 1) = (for _ in 1:n, _ in 1:length(sys.spins); spin_flip!(sys, alg); end)
```

## Multicanonical

The adaptive weight records visits and is refined between sampling rounds.

```julia
function main()
    bins = get_centers(logdos_exact_ising2D(8))
    sys = IsingSystem([8, 8])
    init!(sys, :random; rng = Xoshiro(1))
    alg = MetropolisHastingsAlgorithm(Xoshiro(1), MulticanonicalEnsemble(bins))

    for _ in 1:10
        sweep!(sys, alg, 200)
        update_logweight!(alg; mode = :simple)
        reset!(alg)
    end
    return -get_values(logweight(alg))
end

main()
```

## Wang–Landau

The same chain structure uses Wang–Landau's refinement protocol.

```julia
function main()
    bins = get_centers(logdos_exact_ising2D(8))
    sys = IsingSystem([8, 8])
    init!(sys, :random; rng = Xoshiro(1))
    alg = MetropolisHastingsAlgorithm(Xoshiro(1), WangLandauEnsemble(bins))

    for _ in 1:10
        while flatness(MonteCarloX.histogram(alg), support(alg)...) > 1 / 0.8
            sweep!(sys, alg, 100)
        end
        update_logweight!(alg)
        reset!(alg)
    end
    return modification_factor(alg)
end

main()
```

`SAMCEnsemble(bins)` follows the same sampling pattern with a different adaptation protocol.
