# # Parallel Tempering (MPI, full-power schedule) for 2D Ising
#
# Run with:
# mpiexec -n 8 julia --project=docs docs/src/examples/spin_systems/pt_Ising2D_fullpower_mpi.jl
#
# This example follows the practical strategy from
# Bittner, Nussbaumer, Janke (PRL 101, 130603, 2008):
#
# 1) keep a fixed beta ladder,
# 2) monitor exchange acceptance (target around 50%),
# 3) adapt local decorrelation effort between exchanges using tau_int.
#
# Here, each rank hosts one replica. After each exchange attempt, the
# replica performs an index-dependent number of local sweeps. That sweep
# budget is periodically recomputed from measured energy autocorrelation
# times per ladder index.

# %% #src
import Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
Pkg.instantiate()
include(joinpath(@__DIR__, "..", "defaults.jl"))

using Random, Statistics, StatsBase
using MonteCarloX, MCXSpins, MPI

sweep!(sys, mcmc, n_sweeps) =
    (for _ in 1:n_sweeps, _ in 1:length(sys.spins); spin_flip!(sys, mcmc); end)

function merge_samples_by_index(all_rank_samples::Vector{<:AbstractVector{<:Tuple{<:Integer,<:Real}}}, nindices::Int)
    merged = [Float64[] for _ in 1:nindices]
    for rank_samples in all_rank_samples
        for (idx, e) in rank_samples
            1 <= idx <= nindices || throw(ArgumentError("sample index $idx out of bounds for $nindices ladders"))
            push!(merged[idx], float(e))
        end
    end
    return merged
end

function main()
    L = 8
    nmeasurements = 20_000
    ntherm_init = 2_000

    # Fixed beta ladder (PRL strategy): acceptance is monitored, not dynamically retuned.
    Tmin = 1.5
    Tmax = 3.0

    # Local decorrelation schedule between exchange attempts.
    base_post_exchange_sweeps = 100
    min_post_exchange_sweeps = 10
    max_post_exchange_sweeps = 400

    # Re-estimate tau_int after this many exchange attempts.
    adapt_every_exchanges = 50
    tau_min_points = 400
    tau_lag_cap = 200

    seed = 42

    backend = init(:MPI)
    nreplicas = size(backend)
    nreplicas >= 2 || throw(ArgumentError("MPI PT requires at least 2 ranks"))

    betas    = set_betas(nreplicas, inv(Tmax), inv(Tmin), :uniform)
    chains = [MetropolisSampler(Xoshiro(seed + i), BoltzmannEnsemble(β = betas[i]))
                for i in distribute(nreplicas, backend)]
    sys_list = [init!(IsingSystem([L, L]), :random; rng = mcmc.rng) for mcmc in chains]
    pt       = Population(backend, chains, sys_list)

    on_root(pt) do i, sys, mcmc
        println("════════════════════════════════════════")
        println(" PT Ising2D MPI full-power (L = $(L))  ")
        println(" Ranks = $(nreplicas), Measurements = $(nmeasurements)")
        println("════════════════════════════════════════")
    end

    with_parallel(pt) do i, sys, mcmc
        sweep!(sys, mcmc, ntherm_init)
    end

    local_samples = Tuple{Int,Float64}[]
    sweeps_after_exchange = fill(base_post_exchange_sweeps, nreplicas)
    next_exchange_interval = base_post_exchange_sweeps
    sweeps_since_exchange = 0
    exchange_counter = 0

    for meas in 1:nmeasurements
        with_parallel(pt) do i, sys, mcmc
            sweep!(sys, mcmc, 1)
            push!(local_samples, (indices(pt)[i], energy(sys)))
        end

        sweeps_since_exchange += 1
        if sweeps_since_exchange >= next_exchange_interval
            exchange!(pt, energy)
            exchange_counter += 1
            sweeps_since_exchange = 0

            if exchange_counter % adapt_every_exchanges == 0
                optimize_exchange_interval!(
                    pt,
                    local_samples,
                    sweeps_after_exchange;
                    base_sweeps=base_post_exchange_sweeps,
                    min_sweeps=min_post_exchange_sweeps,
                    max_sweeps=max_post_exchange_sweeps,
                    min_points=tau_min_points,
                    max_lag=tau_lag_cap,
                )

                # Propose a rank-local interval from the current ladder position, then
                # synchronize to one global interval via max-reduction.
                interval_buf = [maximum(sweeps_after_exchange[indices(pt)[i]] for i in members(pt))]
                MPI.Allreduce!(interval_buf, max, backend.comm)
                next_exchange_interval = only(interval_buf)
            end
        end
    end

    stats  = exchange_statistics(pt)
    totals = reduce_to_root!(pt, stats.attempts)
    accs   = reduce_to_root!(pt, stats.accepted)
    rates  = [t > 0 ? a / t : 0.0 for (a, t) in zip(accs, totals)]
    all_samples = MPI.gather(local_samples, backend.comm; root=backend.root)

    on_root(pt) do i, sys, mcmc
        energy_samples = merge_samples_by_index(all_samples, nreplicas)
        taus_final = integrated_autocorrelation_times(energy_samples;
                                                      min_points=tau_min_points,
                                                      max_lag=tau_lag_cap)

        println("PT Ising2D MPI full-power finished")
        println("L = $(L), ranks = $(nreplicas), measurements = $(nmeasurements), exchanges = $(exchange_counter)")
        println("beta range = [$(round(minimum(betas), digits=4)), $(round(maximum(betas), digits=4))]")

        println("\nExchange acceptance by neighboring betas:")
        for i in eachindex(rates)
            println("  (", round(betas[i], digits=4), ", ", round(betas[i + 1], digits=4), ")",
                " -> ", round(rates[i], digits=4))
        end

        println("\nFinal tau_int(E) and post-exchange sweep schedule by beta index:")
        for i in 1:nreplicas
            tau_print = isfinite(taus_final[i]) ? round(taus_final[i], digits=3) : NaN
            println("  beta[$i] = ", round(betas[i], digits=4),
                    ": tau_int(E) = ", tau_print,
                    ", sweeps (last estimate) = ", sweeps_after_exchange[i],
                    ", samples (total) = ", length(energy_samples[i]))
        end

        println("\nMean energy comparison (measured vs exact):")
        logdos = logdos_exact_ising2D(L)
        E_exact = get_centers(logdos)
        for (i, β) in enumerate(betas)
            samples = energy_samples[i]
            mean_exact = mean(E_exact, weights(reweight(logdos, -β .* E_exact)))
            mean_measured = isempty(samples) ? NaN : mean(samples)
            delta_mean = abs(mean_measured - mean_exact)
            println("  beta[$i] = $(round(β, digits=4)): ",
                    "<E>_meas = $(round(mean_measured, digits=3)), ",
                    "<E>_exact = $(round(mean_exact, digits=3)), ",
                    "Δ = $(round(delta_mean, digits=4))")
        end
    end

    finalize!(backend)
    return nothing
end

main()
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
