# # Wang-Landau Sampling of the 2D Ising Model
#
# Wang-Landau sampling [Wang & Landau 2001] estimates the density of states ``g(E)`` by
# building the weights *on the fly*: every accepted step decrements the log-weight of the
# sampled bin by a modification factor ``\ln f``, which pushes the walker away from energies
# it has already seen. Once the energy histogram is flat the factor is reduced
# (``f \to \sqrt{f}``), the histogram is cleared, and the next iteration refines the same
# accumulated estimate.
#
# This is the on-the-fly counterpart to [multicanonical sampling](@ref multicanonical-ensemble), which instead
# alternates fixed-weight production runs with batch weight updates. Both converge to the
# same ``g(E)``, here refereed against the exact result of
# [Beale (1996)](https://doi.org/10.1103/PhysRevLett.76.78).

using Random, StatsBase, Plots, DelimitedFiles
using MonteCarloX, MCXSpins

datadir   = get(ENV, "MCX_EXAMPLE_DATA", normpath(joinpath(@__DIR__, "..", "..", "docs", "src", "data")))   # hide
lw_file   = joinpath(datadir, "wl_Ising2D_logweight.tsv")       # hide
hist_file = joinpath(datadir, "wl_Ising2D_histogram.tsv")       # hide
rerun     = "--rerun" in ARGS || "--reset" in ARGS              # hide
L      = 8
n_iter = 8
nothing # hide

# One sweep is one attempted flip per site; the function barrier keeps the hot loop
# specialized.
sweep!(sys, mcmc, n_sweeps) =
    (for _ in 1:n_sweeps, _ in 1:length(sys.spins); spin_flip!(sys, mcmc); end)
nothing # hide

# The exact density of states supplies both the bin centers and the referee. Not every energy
# of the ``L \times L`` lattice is reachable (``E = 2L^2 - 4`` has no states), so the
# reachable bins are exactly those where the exact ``\ln g`` is finite — and a
# `NegInfBoundary` keeps the walker from wandering outside the tabulated range.
exact  = logdos_exact_ising2D(L)
E      = centers(exact)
finite = isfinite.(values(exact))
nothing # hide

# `flatness` counts empty bins, so under `:mean_over_min` an unreached bin gives `Inf` and the
# check cannot pass until the walker has been everywhere — which is what convergence means. The
# unreachable energies are excluded because the weight says they are forbidden (below), not
# because the check looks away. One guard is still needed and is easy to forget: a flat
# histogram with twenty counts per bin is flat by luck, not by convergence — the accuracy comes
# from the statistics accumulated at each ``\ln f``.
function isflat(mcmc; threshold = 1.2, min_counts = 200)
    lw = logweight(mcmc)
    minimum(Histogram(mcmc).weights[indomain(lw)]) >= min_counts || return false
    return flatness(lw; criterion = :mean_over_min) <= threshold
end
nothing # hide

if rerun || !isfile(lw_file)                                    # hide
sys = IsingSystem([L, L])
init!(sys, :random, rng = Xoshiro(1000))
lw0 = BinnedObject(E, 0.0; boundary = NegInfBoundary())
values(lw0)[.!finite] .= -Inf      # no state has this energy: forbid it, do not merely skip it
mcmc = MetropolisHastingsSampler(Xoshiro(1000), WangLandauEnsemble(lw0; logf = 1.0))
ens = logweight(mcmc)

W    = zeros(length(E), n_iter)   # accumulated log-weights after each iteration
H    = zeros(length(E), n_iter)   # histogram that triggered each reduction
logf = zeros(n_iter)              # modification factor used during each iteration

for it in 1:n_iter
    logf[it] = gain(ens)
    for _ in 1:5_000
        sweep!(sys, mcmc, 100)
        isflat(mcmc) && break
    end
    H[:, it] = Histogram(ens).weights
    adapt!(ens)             # f -> sqrt(f), and rebase the sampled entries
    W[:, it] = values(logweight(ens))
    it < n_iter && reset!(mcmc)    # clear the histogram, keep the estimate and f
end

header = permutedims(["E"; ["iter$(it)" for it in 1:n_iter]])   # hide
mkpath(datadir)                                                 # hide
writedlm(lw_file,   [header; hcat(E, W)], '\t')                 # hide
writedlm(hist_file, [header; hcat(E, H); permutedims(["logf"; logf])], '\t')   # hide
else                                                                # hide
println(stderr, "loaded precomputed results from $(relpath(lw_file)) (pass --rerun to recompute)")  #src
end                                                                 # hide
lwd  = readdlm(lw_file,   '\t'; header = true)[1]                   # hide
hhd  = readdlm(hist_file, '\t'; header = true)[1]                   # hide
E    = lwd[:, 1]; W = lwd[:, 2:end]                                 # hide
H    = hhd[1:length(E), 2:end]                                      # hide
logf = Float64.(hhd[length(E) + 1, 2:end])                          # hide
nothing # hide

# Wang-Landau accumulates ``-\ln g`` in the log-weight, so the estimate is ``-W(E)``, anchored
# at ``E = 0`` exactly as for multicanonical.
exact_v = values(exact) .- exact[0]
i0      = findfirst(==(0.0), E)
logg(w) = (g = -w; g .-= g[i0]; g[.!finite] .= NaN; g)
rmse(w) = sqrt(mean((logg(w)[finite] .- exact_v[finite]) .^ 2))
nothing # hide

# The histograms flatten within each iteration (left), the accumulated estimate converges onto
# the exact curve (middle), and the error falls as the modification factor shrinks (right) —
# the characteristic Wang-Landau trade-off, since the residual error is set by ``\ln f``.
cols = palette(:viridis, n_iter)

p1 = plot(xlabel = "E", ylabel = "counts", title = "histogram per iteration", legend = false)
for it in 1:n_iter
    plot!(p1, E, H[:, it]; lw = 2, color = cols[it])
end

p2 = plot(xlabel = "E", ylabel = "log g(E)", title = "estimated DOS", legend = false)
for it in 1:n_iter
    plot!(p2, E, logg(W[:, it]); lw = 2, color = cols[it])
end
plot!(p2, E, exact_v; lw = 2, color = :black, ls = :dash)

p3 = scatter(logf, [rmse(W[:, it]) for it in 1:n_iter];
             xlabel = "ln f", ylabel = "RMSE", title = "convergence",
             xscale = :log10, yscale = :log10, legend = false, color = :crimson, ms = 5)

plot(p1, p2, p3; layout = (1, 3), size = (1100, 300), margin = 4Plots.mm)

# ## References
#
# - F. Wang, D. P. Landau, *Efficient, multiple-range random walk algorithm to calculate the
#   density of states*, Phys. Rev. Lett. **86**, 2050 (2001).
# - P. D. Beale, *Exact distribution of energies in the two-dimensional Ising model*,
#   Phys. Rev. Lett. **76**, 78 (1996).
