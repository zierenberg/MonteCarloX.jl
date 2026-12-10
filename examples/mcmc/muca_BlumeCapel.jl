# # Multicanonical Sampling of the Blume-Capel Model
#
# Illustration of multicanonical sampling in only part of the Hamiltonian
# [Zierenberg, Fytas & Janke 2015].
# Specifically, the Hamiltonian of the Blume-Capel model reads
# ```math
#    H = -J\sum_{ij}s_i s_j + \Delta\sum_i s_i^2
# ```
# The spin-spin interaction remains in the canonical (Boltzmann) ensemble
# while we construct a multicanonical ensemble for the crystal-field term.
# Depending on the temperature, a change in ``\Delta`` induces no transition,
# a second-order, or a first-order phase transition.

using Random, StatsBase, Plots, DelimitedFiles
using MonteCarloX, MCXSpins

datadir   = get(ENV, "MCX_EXAMPLE_DATA", normpath(joinpath(@__DIR__, "..", "..", "docs", "src", "data")))  # hide
hist_file = joinpath(datadir, "muca_BlumeCapel_histogram.tsv")     # hide
lw_file   = joinpath(datadir, "muca_BlumeCapel_logweight.tsv")     # hide
diag_file = joinpath(datadir, "muca_BlumeCapel_diagnostics.tsv")   # hide
rerun     = "--rerun" in ARGS || "--reset" in ARGS                 # hide

L                     = 8
T                     = 0.9
seed                  = 42
num_iter              = 20
thermalization_sweeps = 200        # one sweep = one attempted flip per site
recording_sweeps      = 16_000
nothing # hide

# ## A log-weight per observable
#
# The two interaction terms are sampled differently: the pairwise energy under a Boltzmann
# weight, the crystal field ``\sum_i s_i^2`` under a multicanonical one. The target is their
# sum, written over the two observables the interactions already expose by name, `:E_pair`
# and `:M2`.
#
# What each interaction term has to supply follows from its own weight: the Boltzmann term is 
# linear, so the **delta** ``\Delta E_{\rm pair}`` determines its change; the multicanonical term
# is not, so it needs the new and old values of ``\sum_i s_i^2``. `spin_flip!` reads both off the
# interaction caches and hands them to `accept!` — the generic update covers the composite
# ensemble, with nothing model-specific to write.

# ## Multicanonical iteration
#
# Each iteration thermalizes, records a histogram, and updates weights using the
# recursive scheme (Berg, 1996; Janke, 1998), which accumulates statistics across
# iterations for more stable convergence than the trivial ``W -= \log H`` rule. We
# smooth the weights, and track acceptance, histogram flatness, and round trips
# through the observable range — keeping every iteration to watch convergence.

# One sweep is one attempted flip per site; the function barriers keep the hot loops
# specialized. The recording variant — same name, one more argument — tracks Σ s² round trips
# through the `:M2` term's cache after every flip.

sweep!(sys, mcmc, n_sweeps) =
    (for _ in 1:n_sweeps, _ in 1:length(sys.spins); spin_flip!(sys, mcmc); end)

function sweep!(sys, mcmc, roundtrips, n_sweeps)
    for _ in 1:n_sweeps, _ in 1:length(sys.spins)
        spin_flip!(sys, mcmc)
        update!(roundtrips, sys.interactions.M2.cache.val)
    end
end

if rerun || !isfile(lw_file)                                       # hide
sys     = BlumeCapelSystem([L, L])
N_sites = length(sys.spins)
s2_min, s2_max = 0, N_sites                  ## Σ s² ranges over 0 … N

lw  = BoltzmannEnsemble(:E_pair; T = T) + MulticanonicalEnsemble(:M2, s2_min:1:s2_max)
mcmc = MetropolisHastingsSampler(Xoshiro(seed), lw)

roundtrips = Roundtrips(s2_min + 0.01 * N_sites, s2_max - 0.01 * N_sites)

s2 = collect(get_centers(MonteCarloX.histogram(mcmc, :M2)))
H  = zeros(length(s2), num_iter)      # recorded histogram of each iteration
W  = zeros(length(s2), num_iter)      # log-weights after each iteration
acceptrate    = zeros(num_iter)
flatness_log  = zeros(num_iter)
roundtrip_log = zeros(num_iter)

for iter in 1:num_iter
    sweep!(sys, mcmc, thermalization_sweeps)
    reset!(mcmc)
    reset!(roundtrips)
    sweep!(sys, mcmc, roundtrips, recording_sweeps)
    update_logweight!(mcmc, :M2; mode = :recursive)
    smooth!(logweight(mcmc, :M2), (s2_min, s2_max); window = 3)
    H[:, iter]       = get_values(MonteCarloX.histogram(mcmc, :M2))
    W[:, iter]       = get_values(logweight(mcmc, :M2))
    acceptrate[iter]    = acceptance_rate(mcmc)
    flatness_log[iter]  = flatness(MonteCarloX.histogram(mcmc, :M2), s2_min, s2_max)
    roundtrip_log[iter] = roundtrips.count
end

header = permutedims(["s2"; ["iter$(it)" for it in 1:num_iter]])   # hide
mkpath(datadir)                                                    # hide
writedlm(hist_file, [header; hcat(s2, H)], '\t')                   # hide
writedlm(lw_file,   [header; hcat(s2, W)], '\t')                   # hide
writedlm(diag_file, ["iter" "acceptrate" "flatness" "roundtrips";  # hide
                     hcat(1:num_iter, acceptrate, flatness_log, roundtrip_log)], '\t')  # hide
else                                                               # hide
println(stderr, "loaded precomputed results from $(relpath(lw_file)) (pass --rerun to recompute)")  #src
end                                                                # hide
hh = readdlm(hist_file, '\t'; header = true)[1]                    # hide
ll = readdlm(lw_file,   '\t'; header = true)[1]                    # hide
dd = readdlm(diag_file, '\t'; header = true)[1]                    # hide
s2 = hh[:, 1]; H = hh[:, 2:end]; W = ll[:, 2:end]                  # hide
acceptrate = dd[:, 2]; flatness_log = dd[:, 3]; roundtrip_log = dd[:, 4]  # hide
num_iter = size(H, 2)                                              # hide
nothing # hide

# ## Convergence
#
# We track the acceptance rate, histogram flatness (`max/mean`, → 1 when flat),
# and the number of round trips through the observable range.

p1 = plot(acceptrate; xlabel = "iteration", ylabel = "acceptance rate",
          label = nothing, ylims = (0, 1))
p2 = plot(flatness_log; xlabel = "iteration", ylabel = "flatness (max/mean)",
          label = nothing, yscale = :log10)
hline!(p2, [2.0]; ls = :dash, color = :gray, label = "threshold")
p3 = plot(roundtrip_log; xlabel = "iteration", ylabel = "round trips", label = nothing)
plot(p1, p2, p3; layout = (1, 3), size = (980, 260), margin = 4Plots.mm)

# ## Histograms and log-weights
#
# Each iteration refines the estimated log-DOS for ``\sum_i s_i^2``. Converged
# iterations show a flat histogram (left) and a smooth log-weight (right).

cols = palette(:viridis, max(num_iter, 2))

ph = plot(xlabel = "∑ sᵢ²", ylabel = "counts", title = "MUCA histograms",
          legend = false, ylims = (0, maximum(H[:, 1]) * 1.2))
for it in 1:num_iter
    plot!(ph, s2, H[:, it]; lw = 2, color = cols[it])
end

pw = plot(xlabel = "∑ sᵢ²", ylabel = "-log w", title = "MUCA log-weights", legend = false)
for it in 1:num_iter
    plot!(pw, s2, -W[:, it] .+ W[1, it]; lw = 2, color = cols[it])
end

plot(ph, pw; layout = (1, 2), size = (960, 320), margin = 4Plots.mm)

# ## References
#
# - J. Zierenberg, N. G. Fytas, W. Janke, *Parallel multicanonical study of the three-dimensional
#   Blume-Capel model*, Phys. Rev. E **91**, 032126 (2015).
#   [doi:10.1103/PhysRevE.91.032126](https://doi.org/10.1103/PhysRevE.91.032126)
# - M. Blume, *Theory of the first-order magnetic phase change in UO₂*, Phys. Rev. **141**, 517 (1966).
#   [doi:10.1103/PhysRev.141.517](https://doi.org/10.1103/PhysRev.141.517)
# - H. W. Capel, *On the possibility of first-order phase transitions in Ising systems of triplet
#   ions with zero-field splitting*, Physica **32**, 966 (1966).
#   [doi:10.1016/0031-8914(66)90027-9](https://doi.org/10.1016/0031-8914(66)90027-9)
