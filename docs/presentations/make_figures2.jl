# Additional slide figures for the "established comp-phys audience" revision.
# Run: julia --project=examples docs/presentations/make_figures2.jl

using Random, StatsBase, Plots, DelimitedFiles
using MonteCarloX, MCXSpins
default(fontfamily="Helvetica", legendfontsize=12, guidefontsize=15, titlefontsize=16, tickfontsize=12)

datadir = joinpath(@__DIR__, "..", "src", "data")
outdir  = @__DIR__

# ---------------------------------------------------------------------------
# A. Ising: Metropolis / Heat Bath / Glauber all sample the same Boltzmann
#    distribution -- same model, three transition kernels.
# ---------------------------------------------------------------------------
L, β, seed = 8, 0.44, 42
therm_sweeps, prod_sweeps, measure_interval = 1_000, 100_000, 5

sweep1!(sys, alg) = (for _ in 1:length(sys.spins); spin_flip!(sys, alg); end)

function run_chain(alg_ctor)
    sys = IsingSystem([L, L]); init!(sys, :random, rng=Xoshiro(seed))
    alg = alg_ctor()
    for _ in 1:therm_sweeps; sweep1!(sys, alg); end
    hasmethod(reset!, Tuple{typeof(alg)}) && reset!(alg)
    energies = Float64[]
    for i in 1:prod_sweeps
        sweep1!(sys, alg)
        i % measure_interval == 0 && push!(energies, energy(sys))
    end
    return energies
end

e_meta = run_chain(() -> MetropolisAlgorithm(Xoshiro(seed); β=β))
e_hb   = run_chain(() -> HeatBathAlgorithm(Xoshiro(seed); β=β))
e_gla  = run_chain(() -> GlauberAlgorithm(Xoshiro(seed); β=β))

exact_logdos = logdos_exact_ising2D(L)
exact_logdos.values .-= exact_logdos[0]
log_dos = exact_logdos.values
log_w   = log_dos .- β .* get_centers(exact_logdos)
finite  = isfinite.(log_w)
log_Z   = reduce((a,b) -> a > b ? a + log1p(exp(b-a)) : b + log1p(exp(a-b)), log_w[finite])
E_exact = get_centers(exact_logdos)
P_exact = zeros(length(log_w)); P_exact[finite] = exp.(log_w[finite] .- log_Z)
edges   = get_edges(exact_logdos.bins[1])

plt = plot(xlabel="E", ylabel="probability", title="2D Ising, L=8, β=0.44: three transition kernels",
           legend=:topright, size=(680, 380), margin=5Plots.mm)
for (es, label, col) in [(e_meta,"Metropolis",:steelblue), (e_hb,"HeatBath",:seagreen), (e_gla,"Glauber",:darkorange)]
    h = StatsBase.normalize(fit(StatsBase.Histogram, es, edges; closed=:left); mode=:probability)
    println(h.edges[1][1:end-1])
    plot!(plt, h.edges[1][1:end-1].+2, h.weights; label=label, lw=2, alpha=0.85, histogram=:step, color=col)
end
mask = isfinite.(P_exact)
plot!(plt, E_exact[mask], P_exact[mask]; label="exact", color=:black, lw=2, ls=:dash)
savefig(plt, joinpath(outdir, "fig_ising_algorithms.png"))
println("wrote fig_ising_algorithms.png")

# ---------------------------------------------------------------------------
# B. Ising multicanonical: raw per-iteration histogram converging to flat,
#    and the resulting log-DOS estimate vs exact (Beale 1996).
# ---------------------------------------------------------------------------
lw = readdlm(joinpath(datadir, "muca_Ising2D_logweight.tsv"), '\t'; header=true)[1]
hh = readdlm(joinpath(datadir, "muca_Ising2D_histogram.tsv"), '\t'; header=true)[1]
E2 = lw[:, 1]; W2 = lw[:, 2:end]; H2 = hh[:, 2:end]
n_iter2 = size(H2, 2)

show_iters = [1, 4, 7, n_iter2]
cols2 = palette(:viridis, length(show_iters))
smallfont = (titlefontsize=11, guidefontsize=10, legendfontsize=9, tickfontsize=9)
p1 = plot(; xlabel="E", ylabel="counts/iter", title="raw histogram",
          legend=:topleft, size=(420,230), smallfont...)
for (k, it) in enumerate(show_iters)
    plot!(p1, E2, H2[:, it]; lw=2, color=cols2[k], label="iter $it")
end

exact2 = logdos_exact_ising2D(L); exact2.values .-= exact2[0]
finite2 = isfinite.(exact2.values)
i0 = findfirst(==(0.0), E2)
logg(w) = (g = -w; g .-= g[i0]; g[.!finite2] .= NaN; g)
p2 = plot(; xlabel="E", ylabel="log g(E)", title="log-DOS estimate",
          legend=:topright, size=(420,230), smallfont...)
plot!(p2, E2, logg(W2[:, end]); lw=2, color=:steelblue, label="MUCA, iter $n_iter2")
plot!(p2, E2, exact2.values; lw=2, color=:black, ls=:dash, label="exact (Beale 1996)")
plot(p1, p2; layout=(2,1), size=(420,460), dpi=220, margin=3Plots.mm)
savefig(joinpath(outdir, "fig_muca_ising.png"))
println("wrote fig_muca_ising.png")

# ---------------------------------------------------------------------------
# C. Blume-Capel crystal field: CustomEnsemble (Boltzmann x Multicanonical)
#    histogram over sum(s_i^2) converging to flat, and quantitative flatness.
# ---------------------------------------------------------------------------
hh3 = readdlm(joinpath(datadir, "muca_BlumeCapel_histogram.tsv"), '\t'; header=true)[1]
dd3 = readdlm(joinpath(datadir, "muca_BlumeCapel_diagnostics.tsv"), '\t'; header=true)[1]
s2 = hh3[:, 1]; H3 = hh3[:, 2:end]
n_iter3 = size(H3, 2)
iters3, flat3 = Int.(dd3[:,1]), dd3[:,3]

show3 = [1, 5, n_iter3]
cols3 = palette(:viridis, length(show3))
q1 = plot(; xlabel="sum s_i^2", ylabel="counts/iter",
          title="raw histogram", legend=:topleft, size=(420,230), smallfont...)
for (k, it) in enumerate(show3)
    plot!(q1, s2, H3[:, it]; lw=2, color=cols3[k], label="iter $it")
end
q2 = plot(iters3, flat3; xlabel="iteration", ylabel="flatness", lw=2,
          title="flatness vs. iteration", legend=false, yscale=:log10,
          color=:steelblue, marker=:circle, ms=4, size=(420,230), smallfont...)
hline!(q2, [2.0]; ls=:dash, color=:gray)
plot(q1, q2; layout=(2,1), size=(420,460), dpi=220, margin=3Plots.mm)
savefig(joinpath(outdir, "fig_bc_muca.png"))
println("wrote fig_bc_muca.png")
