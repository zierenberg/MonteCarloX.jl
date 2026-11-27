# Regenerate the slide figures from the repo's cached example data (no simulation rerun).
# Run: julia --project=examples docs/presentations/make_figures.jl

using DelimitedFiles, Plots, StatsBase
default(fontfamily="Helvetica", legendfontsize=12, guidefontsize=15, titlefontsize=16, tickfontsize=12)

datadir = joinpath(@__DIR__, "..", "src", "data")
outdir  = @__DIR__

# ---------------------------------------------------------------------------
# 1. REWL: reconstructed density of states vs reference implementation and exact
# ---------------------------------------------------------------------------
dos, hdr = readdlm(joinpath(datadir, "sunny_rewl_L20_dos.tsv"), '\t'; header=true)
E = dos[:, 1]
mask = dos[:, 2] .> 0  # finite support only
plt = plot(xlabel="E", ylabel="ln g(E)", title="REWL: 2D Ising L=20",
           legend=:topleft, size=(440, 270), dpi=220, margin=3Plots.mm, lw=2.5)
plot!(plt, E[mask], dos[mask, 4]; label="exact", color=:black, ls=:dash, lw=2)
plot!(plt, E[mask], dos[mask, 2]; label="reference", color=:crimson)
plot!(plt, E[mask], dos[mask, 3]; label="MCX REWL", color=:steelblue)
savefig(plt, joinpath(outdir, "fig_rewl_dos.png"))

# ---------------------------------------------------------------------------
# 2. Parallel tempering: per-replica energy histograms across the beta ladder
# ---------------------------------------------------------------------------
betas = vec(readdlm(joinpath(datadir, "pt_Ising2D_betas.tsv"), '\t'; header=true)[1])
sm    = readdlm(joinpath(datadir, "pt_Ising2D_energies.tsv"), '\t'; header=true)[1]
nrep  = length(betas)
energy_samples = [Float64[] for _ in 1:nrep]
for row in 1:size(sm, 1)
    push!(energy_samples[Int(sm[row, 1])], sm[row, 2])
end

all_E = reduce(vcat, energy_samples)
edges = range(minimum(all_E), maximum(all_E); length=31)  # shared bins across replicas
plt2 = plot(xlabel="E", ylabel="density", title="PT: per-replica energy histograms",
            legend=false, size=(440, 270), dpi=220, margin=3Plots.mm)
cols = palette(:viridis, nrep)
for r in 1:nrep
    es = energy_samples[r]
    isempty(es) && continue
    h = StatsBase.normalize(fit(StatsBase.Histogram, es, edges); mode=:pdf)
    centers = h.edges[1][1:end-1] .+ step(edges)/2
    plot!(plt2, h.edges[1][1:end-1], h.weights;
          color=cols[r], lw=0, seriestype=:bar, bar_width=step(edges), alpha=0.65, linealpha=0)
    i = argmax(h.weights)
    annotate!(plt2, centers[i], h.weights[i] + 0.012, text("β=$(round(betas[r], digits=2))", 9, cols[r], :center))
end
savefig(plt2, joinpath(outdir, "fig_pt_energies.png"))

# ---------------------------------------------------------------------------
# 3. Large-deviation sampling of the OU process terminal value x(T)
# ---------------------------------------------------------------------------
dd = readdlm(joinpath(datadir, "muca_OU_distributions.tsv"), '\t'; header=true)[1]
x_T = dd[:, 1]
dist_direct, is_b0, is_b3, is_b6, _ = dd[:,2], dd[:,3], dd[:,4], dd[:,5], dd[:,6]

mh = readdlm(joinpath(datadir, "muca_OU_iter_hist.tsv"), '\t'; header=true)[1]
muca_flat = mh[:, end]
muca_flat ./= sum(muca_flat) * (x_T[2] - x_T[1])

# exact terminal distribution: OU with x0=mu=0, D=1, theta=1, T=10 -> N(0, 1-e^-20) approx N(0,1)
mean_T, var_T = 0.0, 1.0 * (1 - exp(-20.0))
gauss(x) = exp(-(x - mean_T)^2 / (2var_T)) / sqrt(2pi * var_T)

plt3 = plot(xlabel="x(T)", ylabel="density (log scale)",
            title="large deviations of x(T)",
            legend=false, yscale=:log10, ylims=(1e-6, 2), size=(420, 260), dpi=220, margin=3Plots.mm, lw=2.5)
y_exact  = gauss.(x_T)
y_direct = max.(dist_direct, 1e-12)
y_b3     = max.(is_b3, 1e-12)
y_b6     = max.(is_b6, 1e-12)
y_muca   = max.(muca_flat, 1e-12)
plot!(plt3, x_T, y_exact; color=:black, ls=:dash)
plot!(plt3, x_T, y_direct; color=:gray, alpha=0.8)
plot!(plt3, x_T, y_b3; color=:darkorange)
plot!(plt3, x_T, y_b6; color=:firebrick)
plot!(plt3, x_T, y_muca; color=:steelblue, lw=3)

function label_peak!(plt, x, y, label, color; yfac=1.7)
    i = argmax(y)
    annotate!(plt, x[i], y[i] * yfac, text(label, 9, color, :center))
end
label_peak!(plt3, x_T, y_direct, "direct", :gray)
label_peak!(plt3, x_T, y_b3, "β=3", :darkorange)
label_peak!(plt3, x_T, y_b6, "β=6", :firebrick; yfac=3.0)
label_peak!(plt3, x_T, y_exact, "exact", :black; yfac=0.35)
i_tail = findlast(x -> x <= x_T[end] - 0.8, x_T)
annotate!(plt3, x_T[i_tail], y_muca[i_tail] * 2.0, text("MUCA", 9, :steelblue, :right))
savefig(plt3, joinpath(outdir, "fig_ou_largedev.png"))

println("wrote fig_rewl_dos.png, fig_pt_energies.png, fig_ou_largedev.png")
