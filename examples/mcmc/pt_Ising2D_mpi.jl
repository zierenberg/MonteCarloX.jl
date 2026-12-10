# # Parallel Tempering (MPI) for 2D Ising
#
# Run with:
# mpiexec -n 4 julia --project=docs docs/src/examples/spin_systems/pt_Ising2D_mpi.jl
#
# One MPI rank hosts one replica. The replica exchange protocol [Swendsen & Wang 1986; Hukushima & Nemoto 1996] coordinates
# neighbor swaps via MPI, with energy swap observables passed to the PT
# coordinator. Only scalar data is exchanged; no full system state is transferred.

# %% #src
import Pkg                                          #src
Pkg.activate(joinpath(@__DIR__, ".."))              #src
Pkg.instantiate()                                   #src
include(joinpath(@__DIR__, "..", "defaults.jl"))    #src

using Random, Statistics, StatsBase, Plots
using MonteCarloX: update!
using MonteCarloX, MCXSpins, MPI

MPI.Initialized() || MPI.Init()

# Parameters

L                       = 8
nreplicas               = 4
nmeasurements           = 20_000
ntherm_init             = 2_000
sweeps_between_exchange = 200

Tmin = 1.5
Tmax = 3.0
seed = 42

# Sweep helper

sweep!(sys, mcmc, n_sweeps) =
    (for _ in 1:n_sweeps, _ in 1:length(sys.spins); spin_flip!(sys, mcmc); end)

# Setup

backend = init(:MPI)
nranks = size(backend)
nranks >= 2 || throw(ArgumentError("MPI PT requires at least 2 ranks"))

# One replica per rank. `distribute` says which members this rank owns, so the same script runs
# unchanged over a ThreadsBackend.
betas    = set_betas(nranks, inv(Tmax), inv(Tmin), :uniform)
chains = [MetropolisSampler(Xoshiro(seed + i), BoltzmannEnsemble(β = betas[i]))
            for i in distribute(nranks, backend)]
sys_list = [init!(IsingSystem([L, L]), :random; rng = mcmc.rng) for mcmc in chains]
pt       = Population(backend, chains, sys_list)

on_root(pt) do i, sys, mcmc
    println("════════════════════════════════════════")
    println(" PT Ising2D MPI (L = $(L))              ")
    println(" Ranks = $(nranks), Measurements = $(nmeasurements)")
    println("════════════════════════════════════════")
    println("Thermalization...")
end

with_parallel(pt) do i, sys, mcmc
    sweep!(sys, mcmc, ntherm_init)
end

on_root(pt) do i, sys, mcmc
    println("Starting measurements...")
end

# Main measurement loop. `exchange!` moves the log-weights, so a replica's samples belong to
# whichever rung it held at the time: record the rung as a label and regroup afterwards.

obs = [Measurements((E = energy,)) for _ in 1:size(pt)]
for meas in 1:nmeasurements
    with_parallel(pt) do i, sys, mcmc
        sweep!(sys, mcmc, 1)
        measure!(obs[i], sys; label = indices(pt)[i])
    end
    meas % sweeps_between_exchange == 0 && exchange!(pt, energy)
end

on_root(pt) do i, sys, mcmc
    println("Gathering results...")
end

# Collectives: every rank calls these, only the root gets a result.
rungs  = gather_to_root(pt, [labels(o) for o in obs])
Es     = gather_to_root(pt, [data(o, :E) for o in obs])
stats  = exchange_statistics(pt)
totals = reduce_to_root!(pt, stats.attempts)
accs   = reduce_to_root!(pt, stats.accepted)

on_root(pt) do i, sys, mcmc
    println("Simulation finished!")
    println("\nExchange acceptance rates:")
    for i in eachindex(totals)
        rate = totals[i] > 0 ? accs[i] / totals[i] : 0.0
        println("  (β=$(round(betas[i], digits=3)), β=$(round(betas[i+1], digits=3))): $(round(rate, digits=3))")
    end

    println("\nMean energy comparison:")
    energy_samples = group_samples(rungs, Es, size(pt))
    logdos = logdos_exact_ising2D(L)
    E_exact = get_centers(logdos)
    for (i, β) in enumerate(betas)
        samples = energy_samples[i]
        mean_exact = mean(E_exact, weights(reweight(logdos, -β .* E_exact)))
        mean_measured = isempty(samples) ? NaN : mean(samples)
        delta_mean = abs(mean_measured - mean_exact)
        println("  β=$(round(β, digits=3)): <E>_meas=$(round(mean_measured, digits=1)) vs <E>_exact=$(round(mean_exact, digits=1)) Δ=$(round(delta_mean, digits=2))")
    end
end

finalize!(backend)
# ## References
#
# - R. H. Swendsen, J.-S. Wang, *Replica Monte Carlo simulation of spin-glasses*,
#   Phys. Rev. Lett. **57**, 2607 (1986).
#   [doi:10.1103/PhysRevLett.57.2607](https://doi.org/10.1103/PhysRevLett.57.2607)
# - C. J. Geyer, *Markov chain Monte Carlo maximum likelihood*, in Computing Science and Statistics:
#   Proc. 23rd Symp. on the Interface, p. 156 (1991).
# - K. Hukushima, K. Nemoto, *Exchange Monte Carlo method and application to spin glass simulations*,
#   J. Phys. Soc. Jpn. **65**, 1604 (1996).
#   [doi:10.1143/JPSJ.65.1604](https://doi.org/10.1143/JPSJ.65.1604)
