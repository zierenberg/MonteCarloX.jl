# # Poisson Processes via Kinetic Monte Carlo
#
# A Poisson process is the simplest continuous-time stochastic process:
# events occur independently at a given rate. This example builds homogeneous
# and inhomogeneous Poisson processes directly from the **MonteCarloX.jl**
# kinetic Monte Carlo primitives, showing both the high-level `step!` interface
# and the low-level `next_time` / `next_event` building blocks.

using Random, StatsBase, BenchmarkTools, Plots
using MonteCarloX

# ## Homogeneous Poisson process
#
# A constant rate ``\lambda`` gives exponentially distributed inter-arrival
# times with mean ``1/\lambda``. We model this as a single-channel KMC
# process and validate the inter-arrival statistics.

λ = 1.2
T = 10.0

kmc = KineticSampler(Xoshiro(7))
arrivals = Float64[]

while time(kmc) < T
    t_new, event = step!(kmc, [λ])
    push!(arrivals, t_new)
end

inter_arrival = diff([0.0; arrivals])
println("Events          : ", kmc.steps)
println("Mean inter-arrival — simulation : ", round(mean(inter_arrival); digits=3))
println("Mean inter-arrival — exact      : ", round(1/λ;                 digits=3))

# ## Benchmark: `step!` vs raw `randexp`
#
# The `step!` interface adds minimal overhead over a bare exponential draw.
# We compare both to quantify the cost of the KMC bookkeeping.

println("\nBenchmark: step! interface")
@btime begin
    kmc = KineticSampler(Xoshiro(7))
    arr = Float64[]
    while time(kmc) < $T
        t_new, _ = step!(kmc, [$λ])
        push!(arr, t_new)
    end
end

println("Benchmark: raw randexp")
@btime begin
    rng = Xoshiro(7)
    t   = 0.0
    arr = Float64[]
    while t < $T
        t += randexp(rng) / $λ
        push!(arr, t)
    end
end

# ## Inhomogeneous Poisson process via thinning
#
# When the rate varies with time, exact sampling uses **thinning** (Lewis & Shedler 1979):
# propose candidate times from a dominating homogeneous process at rate ``\lambda_\text{max}``, then accept each candidate with probability  ``\lambda(t) / \lambda_\text{max}``.
# **MonteCarloX.jl** does this when `step!` is given both the rate and a bound,
# `step!(kmc, λ, λ_max)`. The rate is read in absolute time, since the sampler owns the clock.
#
# Handing `step!` the rate *alone* would instead freeze it at the start of the step and draw a
# plain exponential — exact when the rate changes only at events (i.e. with the state), but
# biased here, which is why the bound is not optional.
#
# Here we have two channels with sinusoidal rates:
#
# ```math
# \lambda_1(t) = 0.6 + 0.3\sin(t), \qquad \lambda_2(t) = 0.7 + 0.2\cos(t)
# ```

rate_fn(t)       = [0.6 + 0.3*sin(t),  0.7 + 0.2*cos(t)]
rate_max         = [1.0, 1.0]           ## dominating rates per channel

kmc    = KineticSampler(Xoshiro(7))
T      = 20.0
counts = zeros(Int, 2)
event_times = Float64[]
event_channels = Int[]

while time(kmc) < T
    t_new, event = step!(kmc, rate_fn, rate_max)
    isnothing(event) && break
    counts[event] += 1
    push!(event_times, t_new)
    push!(event_channels, event)
end

## over a run this short the counts are dominated by noise; the mean is the thing to check
expected = [0.6, 0.7] .* T

println("Total events    : ", kmc.steps)
println("Channel counts  : ", counts, "  (expected ", expected, ")")
println("Final time      : ", round(time(kmc); digits=3))

# ## Visualisation
#
# The event time series shows the two channels interleaved. # The marginal inter-arrival distribution should be approximately exponential with a rate equal to the time-averaged total rate.

## inter-arrival histogram vs exponential fit
mean_rate   = mean(sum(rate_fn(t)) for t in event_times)
inter_inhom = diff([0.0; event_times])

p1 = histogram(inter_inhom; bins=30, normalize=:pdf, alpha=0.6,
               label="Inter-arrival", xlabel="Δt", ylabel="Density",
               title="Inhomogeneous inter-arrivals")
ts = range(0, maximum(inter_inhom); length=200)
plot!(p1, ts, mean_rate .* exp.(-mean_rate .* ts);
      lw=2, color=:black, ls=:dash, label="Exp(mean rate)")

t_grid = range(0, T; length=300)
p2 = plot(t_grid, [r[1] for r in rate_fn.(t_grid)]; lw=2, label="λ₁(t)",
          xlabel="Time", ylabel="Rate", title="Time-varying rates")
plot!(p2, t_grid, [r[2] for r in rate_fn.(t_grid)]; lw=2, label="λ₂(t)")
vline!(p2, event_times[event_channels .== 1]; alpha=0.15, color=:gray, label="")

plot(p1, p2; layout=(1,2), size=(900, 280), margin=5Plots.mm)

# ## References
#
# - P. A. W. Lewis, G. S. Shedler, *Simulation of nonhomogeneous Poisson processes by thinning*,
#   Naval Res. Logist. Quart. **26**, 403 (1979).
#   [doi:10.1002/nav.3800260304](https://doi.org/10.1002/nav.3800260304)
# - Y. Ogata, *On Lewis' simulation method for point processes*,
#   IEEE Trans. Inf. Theory **27**, 23 (1981).
#   [doi:10.1109/TIT.1981.1056305](https://doi.org/10.1109/TIT.1981.1056305)
