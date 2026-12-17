# # Spiking network (scheduled events)
#
# Run: `julia examples/kinetic/spiking_network.jl`
#
# Not every continuous-time process has rates. When a neuron spikes, the effect on its
# postsynaptic partners arrives a fixed axonal **delay** later — the time of the next event is
# *known*, not drawn. That is what an [`EventQueue`](@ref) is for: the model pushes future events
# into it, and `step!` pops the earliest and moves the clock to it, instead of drawing a waiting
# time from a total rate.
#
# The queue is an ordinary model-owned container — it holds `(time, event)` pairs and knows
# nothing about neurons. Here it lives as a field of the network, and the network writes into it
# from the same function that applies the event which caused the new one. That function is the
# model's own, handed to `advance!` as its `modify!` callback: MonteCarloX requires nothing of
# the system, not even a method name.

using Random, Statistics, Plots
using MonteCarloX

# ## The network
#
# Leak-free integrate-and-fire neurons on a random directed graph: `K` postsynaptic targets each,
# threshold `θ`, synaptic weight `w`, and an independent Poisson background input per neuron.
# Both event kinds live in the one queue — a background input to neuron `i`, and a synaptic
# arrival at neuron `i` — so the dynamics never need a rate source at all.

mutable struct SpikingNetwork
    v::Vector{Float64}                        ## membrane potentials
    post::Vector{Vector{Int}}                 ## postsynaptic targets
    queue::EventQueue{Tuple{Symbol,Int}}      ## pending (:input | :arrival, neuron)
    θ::Float64                                ## firing threshold
    w::Float64                                ## synaptic weight
    w_in::Float64                             ## background input weight
    rate_in::Float64                          ## background input rate per neuron
    delay::Float64                            ## axonal delay
    rng::Xoshiro
    n_spikes::Int
    spikes::Vector{Tuple{Float64,Int}}        ## recorded (time, neuron), for the raster
end

function SpikingNetwork(N, K; θ=20.0, w=0.5, w_in=1.0, rate_in=10.0, delay=0.01, seed=1)
    rng = Xoshiro(seed)
    post = [rand(rng, 1:N, K) for _ in 1:N]
    net = SpikingNetwork(zeros(N), post, EventQueue{Tuple{Symbol,Int}}(),
                         θ, w, w_in, rate_in, delay, rng, 0, Tuple{Float64,Int}[])
    for i in 1:N                              ## seed one background input per neuron
        push!(net.queue, (randexp(rng) / rate_in, (:input, i)))
    end
    return net
end

# Firing resets by **subtraction** rather than to zero: that conserves charge exactly, which is
# what makes the analytic rate below exact rather than approximate.

function fire!(net::SpikingNetwork, i::Int, t)
    net.v[i] -= net.θ
    net.n_spikes += 1
    push!(net.spikes, (t, i))
    for j in net.post[i]
        push!(net.queue, (t + net.delay, (:arrival, j)))   ## the spike lands one delay later
    end
    return nothing
end

# The model's whole interface to MonteCarloX: apply the event that fired, and schedule whatever
# it causes.

function deliver!(net::SpikingNetwork, event::Tuple{Symbol,Int}, t)
    kind, i = event
    if kind === :input
        net.v[i] += net.w_in
        push!(net.queue, (t + randexp(net.rng) / net.rate_in, (:input, i)))  ## its own next one
    else
        net.v[i] += net.w
    end
    while net.v[i] >= net.θ
        fire!(net, i, t)
    end
    return nothing
end
nothing #hide

# ## Running it
#
# `advance!` is the same loop as for any rate-driven model; only the source differs.

function run_network(N, K; T=100.0, transient=20.0, seed=99, kwargs...)
    net = SpikingNetwork(N, K; kwargs...)
    kmc = KineticSampler(Xoshiro(seed), net -> net.queue)
    advance!(kmc, net, transient; modify! = deliver!)
    n0, t0 = net.n_spikes, time(kmc)
    advance!(kmc, net, T; modify! = deliver!, t0 = t0)
    rate = (net.n_spikes - n0) / (time(kmc) - t0) / N
    return rate, net, kmc
end
nothing #hide

# ## The branching ratio
#
# Each spike delivers ``K w`` of charge and each spike costs ``\theta``, so a spike begets
# ``m = K w / \theta`` further spikes on average. With background input driving ``r_0 =
# r_\text{in} w_\text{in} / \theta`` spikes per neuron per unit time, the stationary rate of the
# subcritical network (``m < 1``) is the geometric sum over generations:
#
# ```math
# r = \frac{r_0}{1 - m}, \qquad m = \frac{K w}{\theta}
# ```

N, K = 1_000, 20
θ, w_in, rate_in = 20.0, 1.0, 10.0
r0 = rate_in * w_in / θ

println("   m  |  measured  |  r₀/(1-m)")
for w in (0.0, 0.25, 0.5, 0.75)
    m = K * w / θ
    rate, _, _ = run_network(N, K; w = w, θ = θ, w_in = w_in, rate_in = rate_in)
    println("  ", rpad(round(m; digits=2), 4), " |   ", rpad(round(rate; digits=4), 7),
            "  |   ", round(r0 / (1 - m); digits=4))
end

# The queue carries a backlog of order `N` pending events throughout, and every one of the
# millions of events pops and pushes against it. That is why it is a **heap**: `push!` and
# `popfirst!` cost `O(log N)` rather than the `O(N)` of keeping a vector sorted, which at a
# 10⁵-event backlog is a ~77× difference per event.

# ## Raster and population rate

rate, net, kmc = run_network(N, K; w = 0.5, θ = θ, w_in = w_in, rate_in = rate_in, T = 25.0)
println("pending events at the end : ", length(net.queue))
println("events processed          : ", kmc.steps)
println("population rate           : ", round(rate; digits=3), " spikes / neuron / s")

## a window of the raster, plus the population rate in 50 ms bins
window = [(t, i) for (t, i) in net.spikes if 20.0 <= t <= 23.0]
p1 = scatter([t for (t, _) in window], [i for (_, i) in window];
             markersize=0.8, markerstrokewidth=0, color=:black, label=nothing,
             xlabel="time (s)", ylabel="neuron", title="Raster")

bin = 0.05
edges = 20.0:bin:23.0
counts = [count(((t, _),) -> e <= t < e + bin, window) for e in edges[1:end-1]]
p2 = plot(edges[1:end-1] .+ bin / 2, counts ./ (N * bin);
          seriestype=:steppost, lw=1.5, label=nothing,
          xlabel="time (s)", ylabel="rate (Hz / neuron)", title="Population rate")
hline!(p2, [rate]; ls=:dash, color=:crimson, lw=1.5, label="mean")

plot(p1, p2; layout=(2, 1), size=(700, 520))
