# Population templates

A population coordinates multiple samplers for collective operations. The examples use
`with_parallel` and `exchange!`; the same population abstraction supports different backends.

```julia
using Random, StatsBase, MonteCarloX, MCXSpins

sweep!(sys, alg, n = 1) = (for _ in 1:n, _ in 1:length(sys.spins); spin_flip!(sys, alg); end)
```

## Parallel tempering

Members exchange temperatures. Label each measurement by the current rung, then regroup
samples by rung.

```julia
function main(backend = init(:threads))
    nreplicas = 4
    betas = set_betas(nreplicas, 0.3, 0.7, :uniform)
    alg_list = [MetropolisAlgorithm(Xoshiro(i), BoltzmannEnsemble(β = betas[i]))
                for i in distribute(nreplicas, backend)]
    sys_list = [init!(IsingSystem([8, 8]), :random; rng = alg.rng) for alg in alg_list]
    pt = Population(backend, alg_list, sys_list)
    obs = [Measurements((E = energy,)) for _ in 1:size(pt)]

    for _ in 1:100
        with_parallel(pt) do i, sys, alg
            sweep!(sys, alg, 5)
            measure!(obs[i], sys; label = indices(pt)[i])
        end
        exchange!(pt, energy)
    end

    per_rung = group_samples(gather_to_root(pt, [labels(o) for o in obs]),
                             gather_to_root(pt, [data(o, :E) for o in obs]), size(pt))
    return mean.(per_rung)
end

main()
```

## Parallel multicanonical sampling

Independent chains share one learned weight. Histograms are combined, the weight is refined
on the root, and the result is distributed back to members.

```julia
function main(backend = init(:threads))
    nreplicas = 2
    bins = get_centers(logdos_exact_ising2D(8))
    alg_list = [MetropolisHastingsAlgorithm(Xoshiro(i), MulticanonicalEnsemble(bins))
                for i in distribute(nreplicas, backend)]
    sys_list = [init!(IsingSystem([8, 8]), :random; rng = alg.rng) for alg in alg_list]
    pop = Population(backend, alg_list, sys_list)

    for _ in 1:5
        with_parallel(pop) do i, sys, alg
            sweep!(sys, alg, 200 ÷ size(pop))
        end
        merge_statistics!(pop)
        on_root(pop) do i, sys, alg
            update_logweight!(alg; mode = :simple)
        end
        distribute_logweight!(pop)
    end
    return on_root(pop) do i, sys, alg
        -get_values(logweight(alg))
    end
end

main()
```

## Replica-exchange Wang–Landau

Each member learns one energy window. WHAM combines the converged windows into a density of
states.

```julia
function main(backend = init(:threads))
    L = 8
    n_windows = 3
    wins = split_support((-2L^2):4:(2L^2), n_windows, 0.6)
    pop = Population(backend, n_windows) do w
        alg = MetropolisHastingsAlgorithm(Xoshiro(w),
            WangLandauEnsemble(wins[w]; boundary = NegInfBoundary()))
        (alg, init!(IsingSystem([L, L]), :random; rng = alg.rng))
    end

    for _ in 1:5
        with_parallel(pop) do i, sys, alg
            sweep!(sys, alg, 100)
        end
        converged = with_parallel(pop; combine = &) do i, sys, alg
            flatness(MonteCarloX.histogram(alg), support(alg)...) <= 1 / 0.8
        end
        converged && break
    end
    return wham(pop)
end

main()
```

Do not treat samples from an unconverged Wang–Landau run as equilibrium samples: the weight is
still changing. The converged tables provide the density of states.

## Collective operations

Under MPI, all workers must call each collective. Plain accessors do not communicate.

| Collective | Plain |
|---|---|
| `reduce_to_root!`, `broadcast_from_root!`, `gather_to_root` | `members`, `indices`, `size` |
| `merge_statistics!`, `distribute_logweight!`, `wham` | `exchange_statistics` |
| `exchange!`, `with_parallel(f, pop; combine)` | `algorithms`, `systems` |
