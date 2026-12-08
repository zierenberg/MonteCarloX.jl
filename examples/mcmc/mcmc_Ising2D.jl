# # Standard MCMC Algorithms for the 2D Ising Model
#
# This example gives an overview of the standard Markov-chain Monte Carlo (MCMC)
# algorithms for the 2D Ising model with Hamiltonian
# ``H = -J\sum_{\langle ij\rangle} s_i s_j``: Metropolis [Metropolis et al. 1953], Heat Bath [Geman & Geman 1984], and Glauber [Glauber 1963].
# We cover three topics: (1) system implementations and their runtime, (2) the
# sampling algorithms themselves, and (3) validation against the exact solution.
#
# (Importance sampling proper — reweighting samples drawn from one distribution to
# estimate another — is a distinct technique; see the reweighting example.)
import Pkg; Pkg.activate(joinpath(@__DIR__, "..")); Pkg.instantiate()  #src

using Random, StatsBase, Plots, BenchmarkTools
using MonteCarloX, MCXSpins
using Graphs, SparseArrays

# ## System implementations
#
# **MonteCarloX.jl** provides several ways to represent the 2D Ising model,
# trading generality for performance:
#
# - `IsingSystem([L,L])`: periodic hypercubic lattice with NTuple neighbors (fastest)
# - `IsingSystem(graph)`: arbitrary graph, Vector neighbors
# - `IsingSystem(J)`: sparse coupling matrix, arbitrary topology
#
# The problem: an ``L \times L`` lattice at inverse temperature ``\beta`` just below the
# critical ``\beta_c = \ln(1+\sqrt2)/2 \approx 0.4407``. One seed feeds every run below, so
# all algorithms start from the same configuration and the same random stream.

L    = 8;
β    = 0.44;
seed = 42;

sys_lattice = IsingSystem([L, L])
init!(sys_lattice, :random, rng=Xoshiro(seed))

grid_graph = Graphs.SimpleGraphs.grid([L, L]; periodic=true)
sys_graph  = IsingSystem(grid_graph)
init!(sys_graph,  :random, rng=Xoshiro(seed))

sys_matrix = IsingSystem(SparseMatrixCSC{Float64,Int}(adjacency_matrix(grid_graph)))
init!(sys_matrix, :random, rng=Xoshiro(seed))

alg_bench = MetropolisAlgorithm(Xoshiro(seed), BoltzmannEnsemble(β=β))

println("Lattice Ising (NTuple neighbors):")
@btime spin_flip!($sys_lattice, $alg_bench)
println("Graph-based Ising:")
@btime spin_flip!($sys_graph,  $alg_bench)
println("Matrix-coupling Ising:")
@btime spin_flip!($sys_matrix, $alg_bench)

# The lattice implementation is fastest because it uses compile-time known
# NTuple neighbors for the periodic hypercubic lattice. The graph-based version
# is the most flexible — it works for any lattice geometry or connectivity.

# ## Custom acceptance rule
#
# For the 2D Ising model ``\Delta E \in \{-8,-4,0,4,8\}``, so the two non-trivial
# acceptance probabilities can be precomputed and `exp` never called in the loop. Such a
# driver joins **MonteCarloX.jl** as an `AbstractAcceptAlgorithm` that replaces only the
# accept decision: it carries the usual counters and the target log-weight, and inherits the
# rest of the hook chain (`propose_state` → `delta_interactions` → `accept!` → `modify!`).

mutable struct IsingTableMetropolis{E,R<:AbstractRNG} <: AbstractAcceptAlgorithm
    rng       :: R
    logweight :: E
    p4        :: Float64
    p8        :: Float64
    steps     :: Int
    accepted  :: Int
end

IsingTableMetropolis(rng::AbstractRNG; β::Real) =
    IsingTableMetropolis(rng, BoltzmannEnsemble(β=β), exp(-4β), exp(-8β), 0, 0)

# The target declares which observables it is built on, and `accept!` is handed one named
# field per declared observable. A Boltzmann weight on the energy declares only `:E`, so the
# single field is the local `ΔE` — integer here, which is what the table needs.

@inline function MonteCarloX.accept!(alg::IsingTableMetropolis, Δ::NamedTuple)
    ΔE = Δ.E
    alg.steps += 1
    ΔE <= 0 && (alg.accepted += 1; return true)
    p   = ΔE == 4 ? alg.p4 : alg.p8
    acc = rand(alg.rng) < p
    alg.accepted += acc
    return acc
end

sys_table = IsingSystem([L, L])
init!(sys_table, :random, rng=Xoshiro(seed))
alg_table = IsingTableMetropolis(Xoshiro(seed); β=β)

println("Standard Metropolis + Xoshiro:")
@btime spin_flip!($sys_lattice, $alg_bench)
println("IsingTableMetropolis + Xoshiro:")
@btime spin_flip!($sys_table, $alg_table)

# ## Simulation template
#
# With the hooks in place the simulation is a template in which the algorithm is the only
# thing that changes. The run lengths are arguments, so the hot loops see locals.

function run_mcmc!(sys, alg; therm_sweeps = 1_000, prod_sweeps = 10_000, measure_interval = 10)
    N = length(sys.spins)
    measurements = Measurements((energy = energy, magnetization = magnetization); interval = measure_interval)
    for _ in 1:(N * therm_sweeps); spin_flip!(sys, alg); end
    reset!(alg)
    for step in 1:(N * prod_sweeps)
        spin_flip!(sys, alg)
        measure!(measurements, sys, step)                # the interval counts these
    end
    energies = measurements[:energy].data
    mags     = measurements[:magnetization].data
    return (; energies, mags,
              avg_E = mean(energies) / N,
              avg_M = mean(abs.(mags)) / N)
end
nothing #hide

# ## Validation helper
#
# The exact energy distribution follows the Boltzmann weights applied to the
# exact density of states (Beale 1996). `plot_algorithms` overlays
# the sampled histograms of all algorithms against this reference.

exact_logdos          = logdos_exact_ising2D(L)
exact_logdos.values .-= exact_logdos[0]
log_dos  = exact_logdos.values
log_w    = log_dos .- β .* get_centers(exact_logdos)
log_Z    = reduce((a,b) -> a > b ? a + log1p(exp(b-a)) : b + log1p(exp(a-b)),
                  filter(isfinite, log_w))
mask     = isfinite.(log_dos)
E_exact  = get_centers(exact_logdos)
P_exact  = zeros(length(log_w))
P_exact[mask] = exp.(log_w[mask] .- log_Z)

function plot_algorithms(results, labels)
    p_ts   = plot(xlabel="Measurement step", ylabel="Energy",
                  title="Time series", legend=:topright)
    p_dist = plot(xlabel="Energy", ylabel="Probability",
                  title="Distribution vs exact", legend=:topright)
    cols = palette(:tab10)
    for (i, (res, label)) in enumerate(zip(results, labels))
        plot!(p_ts, res.energies; lw=1, color=cols[i])
        edges = get_edges(exact_logdos.bins[1])
        hist  = fit(Histogram, res.energies, edges, closed=:left)
        dist  = StatsBase.normalize(hist; mode=:probability)
        plot!(p_dist, dist; label=label, lw=2, color=cols[i])
    end
    mask = isfinite.(P_exact)
    plot!(p_dist, E_exact[mask], P_exact[mask];
          label="Exact", color=:black, lw=2, ls=:dash)
    return plot(p_ts, p_dist; layout=(1,2), size=(980,320), margin=4Plots.mm)
end
nothing #hide

# ## Metropolis
#
# The Metropolis-Hastings algorithm accepts a proposed spin flip with
# probability ``\min(1, e^{-\beta\Delta E})``. It is the standard workhorse
# for spin systems: simple, general, and efficient.

sys_meta = IsingSystem([L, L])
init!(sys_meta, :random, rng=Xoshiro(seed))
res_meta = run_mcmc!(sys_meta, MetropolisAlgorithm(Xoshiro(seed), BoltzmannEnsemble(β=β)))

plot_algorithms([res_meta], ["Metropolis"])

# ## Heat Bath
#
# The Heat Bath algorithm accepts with probability ``1/(1+e^{\beta\Delta E})``,
# which corresponds to directly sampling the conditional distribution of a
# single spin given its neighbours. It tends to have shorter autocorrelation
# times than Metropolis at low temperatures.

sys_hb = IsingSystem([L, L])
init!(sys_hb, :random, rng=Xoshiro(seed))
res_hb = run_mcmc!(sys_hb, HeatBathAlgorithm(Xoshiro(seed), BoltzmannEnsemble(β=β)))

plot_algorithms([res_hb], ["HeatBath"])

# ## Gibbs with weighted local states
#
# The same heat-bath update can be expressed as a Gibbs conditional. The existing system
# interface supplies the current spin and its alternative, with log-weights ``-\beta\Delta E``.
# `spin_flip!` applies the
# selected state through the system's normal update hooks, including its observable caches.
# Unchanged selections leave the system and its caches untouched.

sys_gibbs = IsingSystem([L, L])
init!(sys_gibbs, :random, rng=Xoshiro(seed))
conditional = HeatBathConditional(BoltzmannEnsemble(β=β))
alg_gibbs = GibbsAlgorithm(Xoshiro(seed), conditional)

println("2D Ising heat bath, full spin update:")
@btime spin_flip!($sys_hb, $(HeatBathAlgorithm(Xoshiro(seed), BoltzmannEnsemble(β=β))))
println("2D Ising Gibbs, full spin update:")
@btime spin_flip!($sys_gibbs, $alg_gibbs)

res_gibbs = run_mcmc!(sys_gibbs, alg_gibbs)
plot_algorithms([res_gibbs], ["Gibbs"])

# ## Glauber
#
# The Glauber dynamics use the same acceptance probability as Heat Bath and
# are equivalent for spin-``1/2`` systems. The distinction matters for systems
# with more than two spin states, where Glauber uses a linearised transition
# rate rather than the exact conditional distribution.

sys_gla = IsingSystem([L, L])
init!(sys_gla, :random, rng=Xoshiro(seed))
res_gla = run_mcmc!(sys_gla, GlauberAlgorithm(Xoshiro(seed), BoltzmannEnsemble(β=β)))

plot_algorithms([res_gla], ["Glauber"])

# ## Comparison
#
# All four algorithms sample the same Boltzmann distribution. Overlaying
# them confirms that the choice of algorithm does not affect the physics,
# only the efficiency.

plot_algorithms(
    [res_meta, res_hb, res_gibbs, res_gla],
    ["Metropolis", "HeatBath", "Gibbs", "Glauber"]
)

println("Average energy per spin:")
println("  Exact      : ", round(sum(E_exact .* P_exact) / L^2; digits=3))
println("  Metropolis : ", round(res_meta.avg_E; digits=3))
println("  HeatBath   : ", round(res_hb.avg_E;   digits=3))
println("  Gibbs      : ", round(res_gibbs.avg_E; digits=3))
println("  Glauber    : ", round(res_gla.avg_E;   digits=3))

# ## References
#
# - N. Metropolis, A. W. Rosenbluth, M. N. Rosenbluth, A. H. Teller, E. Teller,
#   *Equation of state calculations by fast computing machines*, J. Chem. Phys. **21**, 1087 (1953).
#   [doi:10.1063/1.1699114](https://doi.org/10.1063/1.1699114)
# - R. J. Glauber, *Time-dependent statistics of the Ising model*, J. Math. Phys. **4**, 294 (1963).
#   [doi:10.1063/1.1703954](https://doi.org/10.1063/1.1703954)
# - S. Geman, D. Geman, *Stochastic relaxation, Gibbs distributions, and the Bayesian restoration
#   of images* (heat-bath / Gibbs sampler), IEEE Trans. PAMI **6**, 721 (1984).
#   [doi:10.1109/TPAMI.1984.4767596](https://doi.org/10.1109/TPAMI.1984.4767596)
