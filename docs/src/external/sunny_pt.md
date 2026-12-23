```@meta
EditURL = "../../../examples/external/sunny/sunny_pt.jl"
```

# Parallel tempering on the 2D Ising model

Four stages, each a single `run_pt_*` function that times system construction, sampling, and
WHAM analysis independently:

1. Sunny native
2. Sunny model + MCX parallel tempering
3. full MCX
4. compare reconstructed density of states and runtime

Reference: [Sunny's PT and WHAM example](https://github.com/SunnySuite/Sunny.jl/blob/main/examples/extra/Advanced_MC/PT_WHAM_ising2d.jl)

Run: `julia --project=examples/external/sunny -t auto examples/external/sunny/sunny_pt.jl`
(append `--rerun` to overwrite the cached results instead of reloading them)

````julia
using Random, Statistics, Plots, Printf, DelimitedFiles, Markdown
using Sunny, MonteCarloX, MCXSpins
import MCXSpins: energy, logdos_exact_ising2D

SEED = 42
L = 20
kT_min, kT_max = 0.5, 10.0
n_replicas = 40
n_therm = 1_000
n_measure = 2_000
measure_interval = 10
exch_interval = 5
````

## 1. Sunny native

We start from the reference workflow, where Sunny manages the system, the proposal, and the
entire parallel-tempering loop.

````julia
function run_pt_sunny(; n_therm=n_therm, n_measure=n_measure)
    t_create = @elapsed begin
        latvecs = Sunny.lattice_vectors(1, 1, 10, 90, 90, 90)
        sys = Sunny.System(Sunny.Crystal(latvecs, [[0, 0, 0]]),
                           [1 => Sunny.Moment(s=1, g=-1)], :dipole; dims=(L, L, 1), seed=0)
        Sunny.polarize_spins!(sys, [0, 0, 1])
        Sunny.set_exchange!(sys, -1.0, Sunny.Bond(1, 1, (1, 0, 0)))
        kT_sched = collect(range(kT_min, kT_max, length=n_replicas))
        PT = Sunny.ParallelTempering(sys, Sunny.LocalSampler(; kT=0, propose=Sunny.propose_flip), kT_sched)
        E_hists = [Sunny.Histogram(bin_size=1.0) for _ in 1:PT.n_replicas]
    end
    t_run = @elapsed begin
        Sunny.step_ensemble!(PT, n_therm, exch_interval)
        for _ in 1:n_measure
            Sunny.step_ensemble!(PT, measure_interval, exch_interval)
            for (j, sampler) in enumerate(PT.samplers)
                E_hists[j][sampler.ΔE] += 1
            end
        end
    end
    t_wham = @elapsed dos = Sunny.WHAM(E_hists, kT_sched; n_iters=10_000)
    dos, PT.n_accept ./ PT.n_exch, (t_create, t_run, t_wham)
end
````

````
run_pt_sunny (generic function with 1 method)
````

## 2. Sunny model + MCX algorithm

Here, we want to show how to use Sunny models with algorithms from MonteCarloX. Since Sunny does not save the energy inside the model, we need a small wrapper and take the opportunity to set up a constructor.

````julia
mutable struct SunnyIsing{S}
    sys::S
    energy::Float64
end
function SunnyIsing(L::Int)
    latvecs = Sunny.lattice_vectors(1, 1, 10, 90, 90, 90)
    sys = Sunny.System(Sunny.Crystal(latvecs, [[0, 0, 0]]),
                       [1 => Sunny.Moment(s=1, g=-1)], :dipole; dims=(L, L, 1))
    Sunny.set_exchange!(sys, -1.0, Sunny.Bond(1, 1, (1, 0, 0)))
    Sunny.polarize_spins!(sys, (0, 0, 1))
    SunnyIsing(sys, Sunny.energy_per_site(sys) * L^2)
end
MCXSpins.energy(s::SunnyIsing) = s.energy
````

To match the interface of a native MonteCarloX system, we overload the `spin_flip!` function. The local `sweep!` then mirrors Sunny's built-in; the only difference is the wrapped single-site step (`accept!` + `setspin!` instead of Sunny's inlined Metropolis test).

````julia
function MCXSpins.spin_flip!(s::SunnyIsing, mcmc)
    site = rand(mcmc.rng, Sunny.eachsite(s.sys))
    prop = Sunny.propose_flip(s.sys, site)
    ΔE = Sunny.local_energy_change(s.sys, site, prop)
    if accept!(mcmc, ΔE)
        Sunny.setspin!(s.sys, prop, site)
        s.energy += ΔE
    end
end

sweep!(sys, mcmc, n) = (for _ in 1:n, _ in 1:L^2; spin_flip!(sys, mcmc); end)
````

````
sweep! (generic function with 1 method)
````

Now we can run the same parallel tempering loop as in the Sunny-native example, but with a MonteCarloX algorithm. The `with_parallel` block handles the parallelization and the replica-exchange logic. Here, we explicitly control the loops which gives us access into the systems internal state at each point in time.

````julia
function run_pt_bridge(; n_therm=n_therm, n_measure=n_measure)
    t_create = @elapsed begin
        kT_sched = collect(range(kT_min, kT_max, length=n_replicas))
        backend = init(:threads)
        chains = [MetropolisSampler(Xoshiro(SEED + r), BoltzmannEnsemble(β = 1 / kT_sched[r]))
                    for r in distribute(n_replicas, backend)]
        systems  = [SunnyIsing(L) for _ in distribute(n_replicas, backend)]
        pt = Population(backend, chains, systems)
        E_hists = [BinnedObject(-2L^2:4:2L^2, 0.0; boundary=ZeroBoundary()) for _ in 1:n_replicas]
    end
    t_run = @elapsed begin
        for _ in 1:(n_therm ÷ exch_interval)
            with_parallel(pt) do r, sys, mcmc
                sweep!(sys, mcmc, exch_interval)
            end
            exchange!(pt, energy)
        end
        for _ in 1:n_measure
            for _ in 1:(measure_interval ÷ exch_interval)
                with_parallel(pt) do r, sys, mcmc
                    sweep!(sys, mcmc, exch_interval)
                end
                exchange!(pt, energy)
            end
            with_parallel(pt) do r, sys, mcmc
                E_hists[indices(pt)[r]][energy(sys)] += 1
            end
        end
    end
    t_wham = @elapsed dos = wham(E_hists, [BoltzmannEnsemble(β = inv(t)) for t in kT_sched], n_iters=10_000)
    dos, exchange_statistics(pt).acceptance, (t_create, t_run, t_wham)
end
````

````
run_pt_bridge (generic function with 1 method)
````

## 3. Full MCX

Finally, we drop the Sunny glue entirely and build the systems from a native `IsingSystem`. The
sampling loop is identical to the bridge — which is exactly the point: once a model exposes
`spin_flip!` and `energy`, the same MonteCarloX algorithm drives it unchanged.

````julia
function run_pt_mcx(; n_therm=n_therm, n_measure=n_measure)
    t_create = @elapsed begin
        kT_sched = collect(range(kT_min, kT_max, length=n_replicas))
        backend = init(:threads)
        chains = [MetropolisSampler(Xoshiro(SEED + r), BoltzmannEnsemble(β = 1 / kT_sched[r]))
                    for r in distribute(n_replicas, backend)]
        systems  = [IsingSystem([L, L]) for _ in distribute(n_replicas, backend)]
        pt = Population(backend, chains, systems)
        E_hists = [BinnedObject(-2L^2:4:2L^2, 0.0; boundary=ZeroBoundary()) for _ in 1:n_replicas]
        for s in systems; init!(s, :up) end
    end
    t_run = @elapsed begin
        for _ in 1:(n_therm ÷ exch_interval)
            with_parallel(pt) do r, sys, mcmc
                sweep!(sys, mcmc, exch_interval)
            end
            exchange!(pt, energy)
        end
        for _ in 1:n_measure
            for _ in 1:(measure_interval ÷ exch_interval)
                with_parallel(pt) do r, sys, mcmc
                    sweep!(sys, mcmc, exch_interval)
                end
                exchange!(pt, energy)
            end
            with_parallel(pt) do r, sys, mcmc
                E_hists[indices(pt)[r]][energy(sys)] += 1
            end
        end
    end
    t_wham = @elapsed dos = wham(E_hists, [BoltzmannEnsemble(β = inv(t)) for t in kT_sched], n_iters=10_000)
    dos, exchange_statistics(pt).acceptance, (t_create, t_run, t_wham)
end
````

````
run_pt_mcx (generic function with 1 method)
````

## 4. Comparison

We time `create`, `run`, and `wham` independently for each implementation, reconstruct the
density of states, and — as in the mcmc examples — cache both the timings and the reconstructed
curves to TSV so the table and figure regenerate without rerunning the simulation. `<p_exch>` is
the mean replica-exchange acceptance over the finite ladder edges.

````julia



    # overlay the exact Beale density of states (MCXSpins) when it is tabulated for this L
    labeled = [("Sunny", sunny_dos), ("MCX bridge", bridge_dos), ("MCX native", mcx_dos)]
    if isfile(joinpath(pkgdir(MCXSpins), "data", "exact_solutions", "ising2D_$(L)x$(L).csv"))
        vex = logdos_exact_ising2D(L; format=:vector)
        push!(labeled, ("exact", (first.(vex), last.(vex))))
    end

    # reconstructed curves on a shared energy grid (NaN where a curve has no data)
    names  = first.(labeled)
    normed = common_logdos((c[2] for c in labeled)...)
    Egrid  = sort(unique(reduce(vcat, [E for (E, _) in normed])))
    pos    = Dict(e => i for (i, e) in enumerate(Egrid))
    dosmat = fill(NaN, length(Egrid), length(names))
    for (j, (E, p)) in enumerate(normed), k in eachindex(E)
        dosmat[pos[E[k]], j] = p[k]
    end

    # mean/min/max replica-exchange acceptance over ladder edges (min flags a tunneling bottleneck)
    pstats(A) = (a = filter(isfinite, A); (mean(a), minimum(a), maximum(a)))
    runs    = (("Sunny native", sunny_t, sunny_A), ("MCX bridge", bridge_t, bridge_A), ("MCX native", mcx_t, mcx_A))
    timemat = reduce(vcat, permutedims([n, t[1], t[2], t[3], pstats(A)...]) for (n, t, A) in runs)

````

The three implementations, timed side by side. `create`/`run`/`wham` are the three timed
stages; `⟨p_exch⟩` is the mean replica-exchange acceptance over the ladder edges (min–max in
parentheses flag a tunneling bottleneck). Identical physics, so the numbers are directly
comparable.


```@raw html
<div class="markdown"><table><tr><th align="right">implementation</th><th align="right">create &#91;s&#93;</th><th align="right">run &#91;s&#93;</th><th align="right">wham &#91;s&#93;</th><th align="right">⟨p_exch⟩ &#40;min–max&#41;</th></tr><tr><td align="right">Sunny native</td><td align="right">0.004</td><td align="right">42.750</td><td align="right">8.351</td><td align="right">0.739 &#40;0.054–0.994&#41;</td></tr><tr><td align="right">MCX bridge</td><td align="right">0.026</td><td align="right">59.106</td><td align="right">5.993</td><td align="right">0.740 &#40;0.067–0.991&#41;</td></tr><tr><td align="right">MCX native</td><td align="right">0.001</td><td align="right">20.412</td><td align="right">6.409</td><td align="right">0.744 &#40;0.068–0.990&#41;</td></tr></table>
</div>
```

The reconstructed log-density of states, all three implementations against the exact Beale
reference — they overlap, which is the correctness check that makes the timing table meaningful.


```@raw html
<img src="data:image/png;base64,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" />
```

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

