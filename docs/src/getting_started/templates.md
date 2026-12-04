# Algorithm templates

Every algorithm as a complete, runnable block: build the system, build the algorithm, run the
loop, return the result. Each is minimal — swap the system and the structure is unchanged.

Each template is one `main()`. That is not decoration: a chain reassigns its state every step,
and Julia's soft-scope rule makes such a loop fail at top level, so the body has to live in a
function — which is also the function barrier that keeps the inner loop fast.

All blocks assume this preamble. MonteCarloX owns no `sweep!`, because what one move means
belongs to your model; this is the one every spin example defines.

```julia
using Random, StatsBase, MonteCarloX, MCXSpins

sweep!(sys, alg, n = 1) = (for _ in 1:n, _ in 1:length(sys.spins); spin_flip!(sys, alg); end)
```

## Metropolis

A linear log-weight, so a local `ΔE` is all the move has to report.

```julia
function main()
    sys = IsingSystem([16, 16])
    init!(sys, :random; rng = Xoshiro(1))
    alg = MetropolisAlgorithm(Xoshiro(1), BoltzmannEnsemble(β = 0.4))
    obs = Measurements((E = energy, M = magnetization))

    sweep!(sys, alg, 100)                       # thermalize
    for _ in 1:1_000
        sweep!(sys, alg)
        measure!(obs, sys)
    end
    return mean(data(obs, :E)), acceptance_rate(alg)
end

main()
```

## Glauber

The same engine under a logistic acceptance; only the balance differs.

```julia
function main()
    sys = IsingSystem([16, 16])
    init!(sys, :random; rng = Xoshiro(1))
    alg = GlauberAlgorithm(Xoshiro(1), BoltzmannEnsemble(β = 0.4))

    sweep!(sys, alg, 100)
    return acceptance_rate(alg)
end

main()
```

## Metropolis–Hastings on a bare function

No system type is needed: the state is whatever your move returns. The target is not linear, so
the move passes the two endpoints.

```julia
function main()
    alg = MetropolisHastingsAlgorithm(Xoshiro(1), x -> -0.5x^2)

    x, samples = 0.0, Float64[]
    for _ in 1:10_000
        x_new = x + randn(alg.rng)
        x = accept!(alg, x => x_new) ? x_new : x
        push!(samples, x)
    end
    return mean(samples), std(samples)          # ≈ 0, ≈ 1
end

main()
```

An asymmetric proposal adds its log ratio: `accept!(alg, x => x_new; correction = logq)`.

## Several observables at once

One field per observable the log-weight declares. A field is a bare delta where that term is
linear, and endpoints otherwise — mixing is the point.

```julia
function main()
    alg = MetropolisHastingsAlgorithm(Xoshiro(1),
              LinearLogWeight(:E, -0.4) + MulticanonicalEnsemble(:M2, 0:1.0:10))

    m = 5.0
    for _ in 1:1_000
        ΔE = randn(alg.rng)
        m_new = clamp(m + randn(alg.rng), 0, 10)
        accept!(alg, (E = ΔE, M2 = m => m_new)) && (m = m_new)
    end
    return acceptance_rate(alg)
end

main()
```

## Rejection sampling

The envelope must dominate the target; the acceptance rate estimates `Z_target / Z_envelope`.

```julia
function main()
    alg = RejectionSampling(Xoshiro(1), x -> 0.0, x -> -0.5x^2)

    samples = Float64[]
    for _ in 1:10_000
        x = 8 * (rand(alg.rng) - 0.5)
        accept!(alg, x) && push!(samples, x)
    end
    return length(samples), acceptance_rate(alg)
end

main()
```

## Heat bath

A select algorithm: one coordinate is resampled from its conditional, nothing is rejected.

```julia
function main()
    sys = IsingSystem([16, 16])
    init!(sys, :random; rng = Xoshiro(1))
    alg = HeatBathAlgorithm(Xoshiro(1), BoltzmannEnsemble(β = 0.4))

    for _ in 1:100, i in eachindex(sys.spins)
        spin_flip!(sys, alg, i)                 # resample! under the hood
    end
    return energy(sys)
end

main()
```

## Gillespie

Continuous time from a rate-based event source. `advance!` owns the loop and calls your
`observe!` and `modify!`.

```julia
mutable struct Decay
    n::Int
end
MonteCarloX.event_source(s::Decay) = [float(max(s.n, 0))]
MonteCarloX.modify!(s::Decay, event, t) = (s.n = max(s.n - 1, 0))
MonteCarloX.observe!(s::Decay, event, t) = nothing

function main()
    sys = Decay(50)
    alg = Gillespie(Xoshiro(1))
    obs = Measurements((n = (s -> float(s.n)),), collect(0.0:0.5:10.0))

    advance!(alg, sys, 10.0; observe! = (s, event, t) -> measure!(obs, s, t))
    return alg.time, sys.n, length(data(obs, :n))
end

main()
```

## Multicanonical

An adaptive log-weight: it records what it visits and rewrites itself between iterations.

```julia
function main()
    bins = get_centers(logdos_exact_ising2D(8))
    sys  = IsingSystem([8, 8])
    init!(sys, :random; rng = Xoshiro(1))
    alg  = MetropolisHastingsAlgorithm(Xoshiro(1), MulticanonicalEnsemble(bins))

    for _ in 1:10
        sweep!(sys, alg, 200)
        update_logweight!(alg; mode = :simple)
        reset!(alg)                             # fresh histogram for the next iteration
    end
    return -get_values(logweight(alg))          # the density of states
end

main()
```

## Wang–Landau

The same loop; `update_logweight!` also halves the modification factor.

```julia
function main()
    bins = get_centers(logdos_exact_ising2D(8))
    sys  = IsingSystem([8, 8])
    init!(sys, :random; rng = Xoshiro(1))
    alg  = MetropolisHastingsAlgorithm(Xoshiro(1), WangLandauEnsemble(bins))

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

`SAMCEnsemble(bins)` is the same again, differing only in its adaptation protocol.

## Cluster updates

A move, not an algorithm: the same `alg` carries the rng and the target, so a hybrid run has one
β and one rng, and replica exchange moves both at once. The scheme holds only scratch and
statistics.

```julia
function main()
    sys   = IsingSystem([16, 16])
    init!(sys, :random; rng = Xoshiro(1))
    alg   = MetropolisAlgorithm(Xoshiro(1), BoltzmannEnsemble(β = 0.44))
    wolff = Wolff()                             # or SwendsenWang()

    for _ in 1:200
        cluster_update!(sys, alg, wolff)
        sweep!(sys, alg)                        # hybrid: ergodicity on Blume-Capel
    end
    return cluster_statistics(wolff)            # (moves, mean_size)
end

main()
```

## Parallel tempering

A [`Population`](@ref) is many chains driven together. The same script runs on threads or MPI —
[`distribute`](@ref) says which members this worker owns. Neighbours trade log-weights, so a
member's samples belong to whichever rung it held at the time: record the rung as a label and
regroup afterwards.

```julia
function main(backend = init(:threads))         # or init(:MPI)
    nreplicas = 4
    betas     = set_betas(nreplicas, 0.3, 0.7, :uniform)
    alg_list  = [MetropolisAlgorithm(Xoshiro(i), BoltzmannEnsemble(β = betas[i]))
                 for i in distribute(nreplicas, backend)]
    sys_list  = [init!(IsingSystem([8, 8]), :random; rng = alg.rng) for alg in alg_list]
    pt        = Population(backend, alg_list, sys_list)
    obs       = [Measurements((E = energy,)) for _ in 1:size(pt)]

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

## Parallel multicanonical

Independent chains sharing one weight function: pool the histograms on the root, refine, send
the result back.

```julia
function main(backend = init(:threads))
    nreplicas = 2
    bins      = get_centers(logdos_exact_ising2D(8))
    alg_list  = [MetropolisHastingsAlgorithm(Xoshiro(i), MulticanonicalEnsemble(bins))
                 for i in distribute(nreplicas, backend)]
    sys_list  = [init!(IsingSystem([8, 8]), :random; rng = alg.rng) for alg in alg_list]
    pop       = Population(backend, alg_list, sys_list)

    for _ in 1:5
        with_parallel(pop) do i, sys, alg
            sweep!(sys, alg, 200 ÷ size(pop))
        end
        merge_statistics!(pop)                  # histograms -> root
        on_root(pop) do i, sys, alg
            update_logweight!(alg; mode = :simple)
        end
        distribute_logweight!(pop)              # refined weights -> everyone
    end
    return on_root(pop) do i, sys, alg
        -get_values(logweight(alg))
    end
end

main()
```

## Replica-exchange Wang–Landau

Each member owns an energy window. [`split_support`](@ref) cuts the windows out of the spectrum
and [`wham`](@ref) solves for one density of states across all of them — no padding, because a
window's log-weight is `-Inf` outside itself.

```julia
function main(backend = init(:threads))
    L         = 8
    n_windows = 3
    wins      = split_support((-2L^2):4:(2L^2), n_windows, 0.6)
    pop       = Population(backend, n_windows) do w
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
    return wham(pop)                            # (energies, log g)
end

main()
```

Nothing is measured during a Wang–Landau run: the weights are still being refined, so the chain
has no stationary distribution. The density of states comes from the converged tables.

## What is collective

Under MPI these must be called by **every** worker. Plain accessors never communicate, so they
are safe inside an `is_root` branch.

| collective | plain |
|---|---|
| [`reduce_to_root!`](@ref), [`broadcast_from_root!`](@ref), [`gather_to_root`](@ref) | [`members`](@ref), [`indices`](@ref), [`size`](@ref) |
| [`merge_statistics!`](@ref), [`distribute_logweight!`](@ref), [`wham`](@ref) | [`exchange_statistics`](@ref) |
| [`exchange!`](@ref), `with_parallel(f, pop; combine)` | [`algorithms`](@ref), [`systems`](@ref) |
