# # Parallel Tempering of the 2D Ising Model
#
# Parallel tempering (replica exchange) [Swendsen & Wang 1986; Hukushima & Nemoto 1996] runs several replicas at different inverse
# temperatures ``\beta``. Each replica performs local Metropolis sweeps, then
# neighboring replicas attempt to swap configurations. The benefit is robust
# sampling across phase transitions and better exploration of rugged energy
# landscapes, via repeated annealing across the temperature schedule.
#
# The loop is intentionally simple: (1) thermalize, (2) run measurement sweeps,
# (3) attempt exchanges, and (4) compare the sampled energy distributions to the
# exact reference.

using Random, Statistics, StatsBase, Plots, DelimitedFiles
using MonteCarloX, MCXSpins, MPI

datadir      = get(ENV, "MCX_EXAMPLE_DATA", normpath(joinpath(@__DIR__, "..", "..", "docs", "src", "data")))  # hide
samples_file = joinpath(datadir, "pt_Ising2D_energies.tsv")    # hide
betas_file   = joinpath(datadir, "pt_Ising2D_betas.tsv")       # hide
rerun        = "--rerun" in ARGS || "--reset" in ARGS          # hide

L                       = 8
nreplicas               = 4
nmeasurements           = 20_000
ntherm_init             = 2_000
ntherm_after_exchange   = 20
sweeps_between_exchange = 200
Tmin, Tmax              = 1.5, 3.0
seed                    = 42
nothing # hide

# ## Sweep helper
#
# One sweep is one attempted single-spin flip per site of one replica (the function
# barrier keeps the hot loop specialized).

sweep!(sys, mcmc, n_sweeps) =
    (for _ in 1:n_sweeps, _ in 1:length(sys.spins); spin_flip!(sys, mcmc); end)
nothing # hide

# ## Serial parallel-tempering run
#
# We build a temperature schedule, thermalize each replica, then alternate between
# measurement sweeps (recording each replica's energy, tagged by its current
# temperature index) and exchange attempts between neighbors.

if rerun || !isfile(samples_file)                               # hide
backend = ThreadsBackend()
betas   = collect(range(inv(Tmin), inv(Tmax); length=nreplicas))
chains = [MetropolisSampler(Xoshiro(seed + i), BoltzmannEnsemble(β = betas[i]))
            for i in distribute(nreplicas, backend)]
sys_list = [init!(IsingSystem([L, L]), :random; rng = mcmc.rng) for mcmc in chains]
pt       = Population(backend, chains, sys_list)

for (sys, mcmc) in zip(sys_list, chains); sweep!(sys, mcmc, ntherm_init); end

# One `Measurements` per replica, labelled with the rung it was sitting on: `exchange!` moves
# the log-weights, so a replica's samples belong to whichever β it held at the time. Recording
# the label through the same schedule keeps it in step with the data -- one object holds both --
# and `sort_samples` puts the traces back together per β. The threads and MPI runs below do the
# same, gathering the `(labels, values)` pairs in one collective.
#+
obs = [Measurements((E = energy,)) for _ in 1:nreplicas]

n_exchanges = nmeasurements ÷ sweeps_between_exchange
for exch in 1:n_exchanges
    with_parallel(pt) do r, sys, mcmc                          # once per member this process owns
        sweep!(sys, mcmc, ntherm_after_exchange)               # re-thermalize after an exchange
        for _ in 1:sweeps_between_exchange                    # measurement sweeps
            sweep!(sys, mcmc, 1)
            measure!(obs[r], sys; label = indices(pt)[r])
        end
    end
    exchange!(pt, energy)                                     # the log-weights move
end

energy_samples = sort_samples(obs, :E, nreplicas)            # sort by β

replica_col = reduce(vcat, [fill(r, length(energy_samples[r])) for r in 1:nreplicas])  # hide
energy_col  = reduce(vcat, energy_samples)                                              # hide
mkpath(datadir)                                                                         # hide
writedlm(samples_file, ["replica" "energy"; hcat(replica_col, energy_col)], '\t')       # hide
writedlm(betas_file,   ["beta"; betas], '\t')                                           # hide
else                                                            # hide
println(stderr, "loaded precomputed results from $(relpath(samples_file)) (pass --rerun to recompute)")  #src
end                                                             # hide
sm    = readdlm(samples_file, '\t'; header = true)[1]          # hide
betas = vec(readdlm(betas_file, '\t'; header = true)[1])       # hide
nreplicas = length(betas)                                      # hide
energy_samples = sort_samples([(Int.(sm[:, 1]), sm[:, 2])], nreplicas)  # hide
nothing # hide

# ## Sampled vs. exact energy distributions
#
# For each temperature the sampled energy histogram sits on top of the exact
# density of states ([Beale 1996](https://doi.org/10.1103/PhysRevLett.76.78))
# reweighted to ``\beta``: the canonical distribution is just importance weights
# ``\log w = \log g(E) - \beta E``, normalized by `weights`.

logdos  = logdos_exact_ising2D(L)          # BinnedObject: centers, bin_edges, values
E_exact = centers(logdos)
E_edges = bin_edges(logdos)
plots = Any[]
for (i, β) in enumerate(betas)
    p_i = plot(xlabel = "energy", ylabel = "probability",
               title = "β = $(round(β, digits = 3))", legend = :topright)
    samples_i = energy_samples[i]
    if !isempty(samples_i)
        hist_i = fit(Histogram, samples_i, E_edges, closed = :left)
        dist_i = StatsBase.normalize(hist_i; mode = :probability)
        plot!(p_i, dist_i; label = "PT", lw = 2, color = :steelblue)
    end
    P_exact = weights(reweight(logdos, -β .* E_exact))
    plot!(p_i, E_exact, P_exact;
          label = "exact", lw = 2, color = :black, ls = :dash)
    push!(plots, p_i)
end
plot(plots...; layout = (2, 2), size = (950, 720), margin = 3Plots.mm)

# ## Joining the schedule: WHAM
#
# Every rung sampled the same spectrum under a different log-weight, which is exactly the input
# WHAM was built for: `sort_samples` has already split the trace per rung, `fit` counts each
# group into the spectrum's bins, and the sources are the schedule the population was built from.
# A production run writes the labelled trace to one file per member and analyses it afterwards;
# here it stays in memory.

hists = [fit(BinnedObject, group, centers(logdos)) for group in energy_samples]
x_wham, log_g = wham(hists, [BoltzmannEnsemble(β = β) for β in betas])

# The result is the density of states up to an additive constant, from canonical runs alone.

exact_at_x = [logdos[xi] for xi in x_wham]
plot(x_wham, log_g .- maximum(log_g); label = "WHAM over the schedule", lw = 2,
     color = :steelblue, xlabel = "energy", ylabel = "log g(E) − max")
plot!(x_wham, exact_at_x .- maximum(exact_at_x); label = "exact", lw = 2,
      color = :black, ls = :dash)

# ## Running in parallel
#
# In parallel tempering each replica already lives at its own temperature, so spreading the
# replicas across threads or MPI ranks is natural: every worker runs one replica's local
# sweeps, and only the scalar energies cross the exchange step. The canonical energy at each
# temperature is unchanged. Both variants reuse the parameters above and cache ⟨E⟩(β) so the
# single-process docs build can compare them.

# ### Threads (shared memory)
#
# One replica per thread over a `ThreadsBackend`; `with_parallel` runs the per-replica sweeps
# concurrently, then the exchange step swaps neighbours. Launch with `julia -t 4`.

pt_threads_file = joinpath(datadir, "pt_Ising2D_threads.tsv")      # hide
if Threads.nthreads() > 1 && (rerun || !isfile(pt_threads_file))   # hide
backend = init(:threads)
betas_p = collect(range(inv(Tmin), inv(Tmax); length=nreplicas))
chains = [MetropolisSampler(Xoshiro(seed + i), BoltzmannEnsemble(β = betas_p[i]))
            for i in distribute(nreplicas, backend)]
sys_list = [init!(IsingSystem([L, L]), :random; rng = mcmc.rng) for mcmc in chains]
pt       = Population(backend, chains, sys_list)

obs = [Measurements((E = energy,)) for _ in 1:size(pt)]
for (sys, mcmc) in zip(sys_list, chains); sweep!(sys, mcmc, ntherm_init); end
for exch in 1:(nmeasurements ÷ sweeps_between_exchange)
    with_parallel(pt) do i, sys, mcmc                      # per-replica sweeps run concurrently
        for _ in 1:sweeps_between_exchange
            sweep!(sys, mcmc, 1)
            measure!(obs[i], sys; label = indices(pt)[i])
        end
    end
    exchange!(pt, energy)                                 # the log-weights move
end
## One collective over the pairs, so a label cannot arrive without its value. A no-op here.
traces = gather_to_root(pt, [(labels(o), data(o, :E)) for o in obs])
meanE  = mean.(sort_samples(traces, size(pt)))        # sort by β, then average
writedlm(pt_threads_file, ["beta" "meanE"; hcat(betas_p, meanE)], '\t')  # hide
end                                                                # hide
nothing # hide

# ### MPI (distributed memory)
#
# One rank per replica; `init(:MPI)` selects the backend and the exchange coordinates swaps
# over MPI, moving only scalar energies. Launch with `mpiexec -n 4 julia`. A full standalone
# template is `examples/mcmc/pt_Ising2D_mpi.jl`.

pt_mpi_file = joinpath(datadir, "pt_Ising2D_mpi.tsv")             # hide
if get(ENV, "MCX_MPI", "0") == "1" && (rerun || !isfile(pt_mpi_file))  # hide
backend = init(:MPI)
betas_p = collect(range(inv(Tmin), inv(Tmax); length=nreplicas))
chains = [MetropolisSampler(Xoshiro(seed + i), BoltzmannEnsemble(β = betas_p[i]))
            for i in distribute(nreplicas, backend)]   # one entry: this rank owns one member
sys_list = [init!(IsingSystem([L, L]), :random; rng = mcmc.rng) for mcmc in chains]
pt       = Population(backend, chains, sys_list)

obs = [Measurements((E = energy,)) for _ in 1:size(pt)]
for (sys, mcmc) in zip(sys_list, chains); sweep!(sys, mcmc, ntherm_init); end
for exch in 1:(nmeasurements ÷ sweeps_between_exchange)
    with_parallel(pt) do i, sys, mcmc                      # just this rank's one member
        for _ in 1:sweeps_between_exchange
            sweep!(sys, mcmc, 1)
            measure!(obs[i], sys; label = indices(pt)[i])
        end
    end
    exchange!(pt, energy)
end
traces = gather_to_root(pt, [(labels(o), data(o, :E)) for o in obs])   # every rank calls it
on_root(pt) do i, sys, mcmc                                                                  # hide
    meanE = mean.(sort_samples(traces, size(pt)))        # sort by β, then average      # hide
    writedlm(pt_mpi_file, ["beta" "meanE"; hcat(betas_p, meanE)], '\t')                     # hide
end                                                                                         # hide
finalize!(backend)
end                                                               # hide
nothing # hide

# ### Canonical energy: serial vs threads vs MPI
#
# All three reproduce the exact ``\langle E \rangle(\beta)`` across the temperature schedule:

if isfile(pt_threads_file) && isfile(pt_mpi_file)                 # hide
dt = readdlm(pt_threads_file, '\t'; header = true)[1]             # hide
dm = readdlm(pt_mpi_file,     '\t'; header = true)[1]             # hide
meanE_serial = [mean(energy_samples[i]) for i in 1:nreplicas]
meanE_exact  = [mean(E_exact, weights(reweight(logdos, -β .* E_exact))) for β in betas]
scatter(betas, meanE_exact; label = "exact", color = :black, ms = 8,
        xlabel = "β", ylabel = "⟨E⟩", legend = :topright)
scatter!(betas, meanE_serial; label = "serial", color = :gray, marker = :xcross, ms = 6)
scatter!(dt[:, 1], dt[:, 2]; label = "threads (×4)", color = :steelblue, marker = :diamond, ms = 5)
scatter!(dm[:, 1], dm[:, 2]; label = "MPI (×4)", color = :crimson, marker = :utriangle, ms = 4)
end                                                               # hide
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
