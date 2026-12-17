# # Hawkes Process (Self-Exciting Point Process)
#
# The Hawkes process [Hawkes 1971] is a self-exciting point process where each event
# increases the instantaneous rate, which then decays exponentially:
#
# ```math
# \lambda(t) = \lambda_0 + \sum_{t_i < t} \alpha \exp\!\left(-\frac{t - t_i}{\tau}\right)
# ```
#
# The process is stationary iff the branching ratio ``n = \alpha\tau < 1``,
# giving mean intensity ``\langle\lambda\rangle = \lambda_0\,/\,(1 - \alpha\tau)``.
#
# We simulate using the inhomogeneous Poisson **thinning algorithm**
# (Lewis & Shedler 1979), which `step!` applies when given a rate and a bound that dominates it.
# The excitation only ever decays between events, so its value *now* is that bound.
using Random, Plots
using MonteCarloX
# ## Simulation
function hawkes_thinning(τ, λ0, α; T_max=100.0, seed=42)
    kmc     = KineticSampler(Xoshiro(seed))
    samples = Float64[]
    while true
        t_now      = time(kmc)
        excitation = sum(α * exp(-(t_now - t) / τ) for t in samples; init=0.0)
        λ(t)       = λ0 + excitation * exp(-(t - t_now) / τ)
        t_next, _  = step!(kmc, λ, λ0 + excitation)
        t_next > T_max && break
        push!(samples, t_next)
    end
    return samples
end
nothing #hide
# ## Parameters and analytical benchmarks
τ, λ0, α = 1.0, 0.2, 0.5          # branching ratio α/τ = 0.5 < 1 (stationary regime)
λ_ana  = λ0 / (1 - α/τ)           # mean intensity
Δt_ana = 1 / λ_ana                # mean inter-event time
T_max  = 10_000 * Δt_ana
samples = hawkes_thinning(τ, λ0, α; T_max)
λ_emp  = length(samples) / T_max
Δt_emp = sum(diff(samples)) / length(diff(samples))
println("          analytical   empirical")
println("  λ     :  $(round(λ_ana;  digits=3))        $(round(λ_emp;  digits=3))")
println("  ⟨Δt⟩  :  $(round(Δt_ana; digits=3))        $(round(Δt_emp; digits=3))")
# ## Plots
t_grid = range(max(0, T_max - 100), T_max; length=1000)
λ_grid = [λ0 + sum(α * exp(-(t - t0) / τ) for t0 in samples if t0 < t; init=0.0) for t in t_grid]
p1 = plot(t_grid, λ_grid; color=:steelblue, lw=1.5, label="λ(t)",
          xlabel="Time", ylabel="λ(t)", legend=:topright)
xlims!(p1, minimum(t_grid), maximum(t_grid))
hline!(p1, [λ_ana]; color=:green, ls=:dash, lw=1.5, label="⟨λ⟩ analytical")
vline!(p1, samples; color=:crimson, alpha=0.3, lw=0.8, label=nothing)

dt     = diff(samples)
t_plot = range(0, maximum(dt) * 1.5; length=200)
p2 = histogram(dt; bins=30, normalize=:pdf, alpha=0.6, color=:crimson,
               label="Simulated Δt", xlabel="Inter-event time Δt", ylabel="Density")
plot!(p2, t_plot, λ_ana .* exp.(-λ_ana .* t_plot);
      color=:green, ls=:dash, lw=2, label="Exp(λ_ana) — reference")
plot(p1, p2; layout=(2, 1), size=(700, 520))

# ## References
#
# - A. G. Hawkes, *Spectra of some self-exciting and mutually exciting point processes*,
#   Biometrika **58**, 83 (1971).
#   [doi:10.1093/biomet/58.1.83](https://doi.org/10.1093/biomet/58.1.83)
# - Y. Ogata, *On Lewis' simulation method for point processes* (thinning),
#   IEEE Trans. Inf. Theory **27**, 23 (1981).
#   [doi:10.1109/TIT.1981.1056305](https://doi.org/10.1109/TIT.1981.1056305)
