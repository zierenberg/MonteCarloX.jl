"""
    muca_Ising2D_mpi.jl

Multicanonical (MUCA) sampling [Berg & Neuhaus 1992; Zierenberg et al. 2013] for 2D Ising model using MPI parallelism.
Run with: mpiexec -n 4 julia --project=docs docs/src/examples/spin_systems/muca_Ising2D_mpi.jl

Each MPI rank runs one independent replica and exchanges histograms via MPI.
"""

# %%                                                #src
import Pkg                                          #src
Pkg.activate(joinpath(@__DIR__, ".."))              #src
Pkg.instantiate()                                   #src
include(joinpath(@__DIR__, "..", "defaults.jl"))    #src

using Random, StatsBase, Plots
using MonteCarloX, MCXSpins
using MPI

# Parameters
L             = 8
n_iter        = 10
sweeps_therm  = 1_000
sweeps_record = 100_000

# Validation and visualization
exact_logdos          = logdos_exact_ising2D(L)
values(exact_logdos) .-= exact_logdos[0]
mask                  = .!isnan.(values(exact_logdos))

function rmse_exact(lw)
    est = -deepcopy(values(lw)) .+ lw[0]
    return sqrt(mean((est[mask] .- values(exact_logdos)[mask]).^2))
end
nothing #hide

# Setup: one replica per rank. `distribute` says which members this rank owns, so the same
# script runs unchanged over a ThreadsBackend.
backend   = init(:MPI)
nreplicas = size(backend)
chains  = [MetropolisSampler(Xoshiro(1000 + i - 1),
                                         MulticanonicalEnsemble(centers(exact_logdos)))
             for i in distribute(nreplicas, backend)]
sys_list  = [init!(IsingSystem([L, L]), :random; rng = mcmc.rng) for mcmc in chains]
pop       = Population(backend, chains, sys_list)

on_root(pop) do i, sys, mcmc
    println("════════════════════════════════════════")
    println(" MPI Multicanonical Ising (L = $(L))    ")
    println(" Members = $(size(pop)), Iterations = $n_iter")
    println("════════════════════════════════════════")
    println("Starting simulation...")
end

# One sweep = one attempted flip per site (function barrier keeps the hot loop specialized)
sweep!(sys, mcmc, n_sweeps) =
    (for _ in 1:n_sweeps, _ in 1:length(sys.spins); spin_flip!(sys, mcmc); end)

# Main iteration loop
mpi_lws = BinnedLogWeight[]
for iter in 1:n_iter
    with_parallel(pop) do i, sys, mcmc
        sweep!(sys, mcmc, sweeps_therm)
        reset!(mcmc)
        sweep!(sys, mcmc, sweeps_record ÷ size(pop))   # each member: 1/n of the sweeps
    end

    merge_statistics!(pop)                            # histograms -> root

    on_root(pop) do i, sys, mcmc
        adapt!(logweight(mcmc); mode = :simple)
        push!(mpi_lws, BinnedLogWeight(logweight(mcmc)))
    end

    distribute_logweight!(pop)                        # refined weights -> everyone
end

on_root(pop) do i, sys, mcmc
    println("Simulation finished!")
    println("Final RMSE (vs exact Beale): $(round(rmse_exact(mpi_lws[end]), digits=4))")
end
finalize!(backend)

# ## References
#
# - B. A. Berg, T. Neuhaus, *Multicanonical ensemble: a new approach to simulate first-order
#   phase transitions*, Phys. Rev. Lett. **68**, 9 (1992).
#   [doi:10.1103/PhysRevLett.68.9](https://doi.org/10.1103/PhysRevLett.68.9)
# - J. Zierenberg, M. Marenz, W. Janke, *Scaling properties of a parallel implementation of the
#   multicanonical algorithm*, Comput. Phys. Commun. **184**, 1155 (2013).
#   [doi:10.1016/j.cpc.2012.12.006](https://doi.org/10.1016/j.cpc.2012.12.006)
# - P. D. Beale, *Exact distribution of energies in the two-dimensional Ising model*,
#   Phys. Rev. Lett. **76**, 78 (1996).
#   [doi:10.1103/PhysRevLett.76.78](https://doi.org/10.1103/PhysRevLett.76.78)
