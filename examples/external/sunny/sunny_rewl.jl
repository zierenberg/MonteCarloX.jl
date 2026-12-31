# # Replica-exchange Wang-Landau on the 2D Ising model
#
# Two stages, each a single `run_rewl_*` function timed independently:
#
# 1. Sunny native
# 2. full MCX
# 3. compare reconstructed density of states and runtime
#
# Reference: [Sunny's REWL example](https://github.com/SunnySuite/Sunny.jl/blob/main/examples/extra/Advanced_MC/REWL_ising2d.jl)
#
# Run: `julia --project=examples/external/sunny -t auto examples/external/sunny/sunny_rewl.jl`
# (append `--rerun` to overwrite the cached results instead of reloading them)

using Random, Statistics, Plots, Printf, DelimitedFiles, Markdown
using StatsBase: Histogram
using MonteCarloX, MCXSpins
import MCXSpins: logdos_exact_ising2D

## Sunny is needed to SIMULATE, never to plot. Gating the import on the same flag as the cache
## lets the docs build render this page from the cached TSV with no Sunny in its environment --
## the same arrangement every other heavy example uses.
rerun = "--rerun" in ARGS || "--reset" in ARGS   #hide
if rerun                                         #hide
    using Sunny                                  #hide
end                                              #hide

SEED = 42
L = 20
n_wins = 4                 # energy windows / replicas
win_overlap = 0.7          # see below: the floor is Sunny's, not ours
n_iters = 20               # Wang-Landau iterations (matches sunny_wl.jl's refinement)
max_hchecks_per_iter = 100 # max flatness checks per iteration
hcheck_interval = 1000     # sweeps between flatness checks
exch_interval = 100        # sweeps between exchange attempts
flatness_p = 0.8
max_drive_sweeps = 10_000  # cap on stage 1
nothing #hide

# `win_overlap` is as small as the comparison allows, not as small as replica-exchange Wang-Landau
# wants. Sunny's `ParallelWangLandau` drives every replica up from the all-up ground state and
# throws `Failed to drive system to energy bounds` at overlap 0.6 and below, so 0.7 is the floor
# here -- windows still ~53 % of the spectrum each. The MCX side has no such limit: it reaches
# 31 %-wide windows (overlap 0.25) and converges to the exact Beale density of states there in
# half the time, because narrow windows are the entire point of the method.

# ## 1. Sunny native
#
# The reference workflow: Sunny owns the windowed systems, the proposals, the exchanges, and the
# Wang-Landau loop, then merges the per-window densities of state.

function run_rewl_sunny()
    latvecs = Sunny.lattice_vectors(1, 1, 10, 90, 90, 90)
    sys = Sunny.System(Sunny.Crystal(latvecs, [[0, 0, 0]]),
                       [1 => Sunny.Moment(s=1, g=-1)], :dipole; dims=(L, L, 1))
    Sunny.set_exchange!(sys, -1.0, Sunny.Bond(1, 1, (1, 0, 0)))
    Sunny.polarize_spins!(sys, (0, 0, 1))
    windows = Sunny.get_windows((-2.0, 2.0), n_wins, win_overlap)
    REWL = Sunny.ParallelWangLandau(; sys, bin_size=1/L^2, propose=Sunny.propose_flip, windows)
    for _ in 1:n_iters
        for _ in 1:max_hchecks_per_iter
            Sunny.step_ensemble!(REWL, hcheck_interval, exch_interval)
            flat = fill(false, length(REWL.samplers))
            Threads.@threads for j in eachindex(REWL.samplers)
                flat[j] = Sunny.check_flat(REWL.samplers[j].hist; p=flatness_p)
            end
            all(flat) && break
        end
        Threads.@threads for sampler in REWL.samplers
            Sunny.reset!(sampler.hist)
            sampler.ln_f /= 2
        end
    end
    E_wins = [Sunny.get_keys(wl.ln_g) for wl in REWL.samplers]
    ln_g_wins = [Sunny.get_vals(wl.ln_g) for wl in REWL.samplers]
    E, ln_g = Sunny.merge(E_wins, ln_g_wins)
    round.(Int, E .* L^2), ln_g          # back to the integer total-energy spectrum
end

# ## 2. Full MCX
#
# Each replica owns one energy window. `split_domain` slices the model's own integer energy
# spectrum into overlapping windows, which a `WangLandauEnsemble` takes as its bins directly;
# the run is three visible stages (drive into the window, sample, join); and [`wham`](@ref)
# solves for the single log-density consistent with every member's histogram, gathered to the
# root with each window's own log-weight as its source.
# The native `IsingSystem` exposes the `spin_flip!`/`energy` interface all of this is built on.
#
# This is REWL assembled from generic MCX pieces -- `Population`, `exchange!`, `wham` -- rather
# than from a bespoke REWL type: combining replica exchange with Wang-Landau needs no new
# machinery beyond the windows themselves.

# Note `MCXSpins.energy` is spelled out everywhere below: Sunny exports an `energy` too, so the
# bare name is ambiguous in this file. It returns an Int, and stays one -- the windows are slices
# of the integer spectrum and `wham` matches their overlaps exactly on it.

function run_rewl_mcx(backend = init(:threads))
    ## Stage 0 - build the population (samplers, systems) with one member per subdomain.
    spectrum = (-2 * L^2):4:(2 * L^2)
    subdomains = split_domain(spectrum, n_wins, win_overlap)
    pop = Population(backend, n_wins) do w
        mcmc = MetropolisSampler(Xoshiro(SEED + w),
                                          WangLandauEnsemble(subdomains[w]; boundary = NegInfBoundary()))
        (mcmc, init!(IsingSystem([L, L]), :random; rng = mcmc.rng))
    end

    sweep!(sys, mcmc, n) =
        (for _ in 1:n, _ in 1:length(sys); spin_flip!(sys, mcmc); end)

    ## Stage 1 — drive each replica into its window
    with_parallel(pop) do m, sys, mcmc
        lo, hi = extrema(domain(logweight(mcmc)))
        heat = MetropolisSampler(mcmc.rng, BoltzmannEnsemble(β = -100.0))
        cool = MetropolisSampler(mcmc.rng, BoltzmannEnsemble(β = 100.0))
        for _ in 1:max_drive_sweeps
            lo <= MCXSpins.energy(sys) <= hi && break
            sweep!(sys, MCXSpins.energy(sys) < lo ? heat : cool, 1)
        end
        lo <= MCXSpins.energy(sys) <= hi ||
            error("member $m never reached its window [$lo, $hi] in $max_drive_sweeps sweeps; " *
                  "raise max_drive_sweeps or widen the windows with win_overlap")
    end

    ## Stage 2 — Wang-Landau with exchanges
    sweeps = 0                                         # one running count for the whole run
    for iter in 1:n_iters
        for _ in 1:max_hchecks_per_iter
            for _ in 1:hcheck_interval
                sweeps += 1
                with_parallel(pop) do m, sys, mcmc
                    sweep!(sys, mcmc, 1)
                end
                sweeps % exch_interval == 0 &&
                    exchange!(pop, MCXSpins.energy; move=:systems)
            end
            ## `combine` reduces over every worker: local flatness is not flatness.
            with_parallel(pop; combine = &) do m, sys, mcmc
                lw = logweight(mcmc)
                seen = sampled(lw)
                flatness(Histogram(mcmc).weights[seen]; criterion=:mean_over_min) <=
                    1 / flatness_p
            end && break
        end
        with_parallel(pop) do m, sys, mcmc
            adapt!(logweight(mcmc))                # halve ln f
            iter < n_iters && reset!(mcmc)              # fresh histogram for the next iteration
        end
    end

    ## Stage 3 — join the windows: each member contributes its histogram and the window it
    ## sampled under, which is all WHAM needs.
    hs = gather_to_root(pop, [MonteCarloX.histogram(mcmc) for mcmc in samplers(pop)])
    ws = gather_to_root(pop, [logweight(mcmc) for mcmc in samplers(pop)])
    x, log_g = wham(hs, ws)
    return round.(Int, x), log_g
end

# ## 3. Comparison
#
# We time each implementation, merge the per-window density of states, and cache both the timings
# and the reconstructed curves to TSV so the table and figure regenerate without rerunning the
# simulation. The exact Beale density of states is overlaid as a referee when tabulated for this `L`.

datadir     = get(ENV, "MCX_EXAMPLE_DATA", normpath(joinpath(@__DIR__, "..", "..", "..", "docs", "src", "data")))  #hide
dos_file    = joinpath(datadir, "sunny_rewl_L$(L)_dos.tsv")     #hide
timing_file = joinpath(datadir, "sunny_rewl_L$(L)_timing.tsv")  #hide

## Restrict each ln-DoS to the common energy window and anchor it to zero at the lowest         #hide
## sampled energy (the Beale convention); `Emax` optionally caps the upper energy.              #hide
function common_logdos(curves...; Emax=nothing)                                                 #hide
    lo = maximum(minimum(E) for (E, _) in curves)                                               #hide
    hi = Emax === nothing ? minimum(maximum(E) for (E, _) in curves) : Emax                     #hide
    map(curves) do (E, log_g)                                                                   #hide
        m = lo .<= E .<= hi                                                                     #hide
        (E[m], log_g[m] .- log_g[m][argmin(E[m])])                                              #hide
    end                                                                                         #hide
end                                                                                             #hide

runstage(label, f) = (print(stderr, label, " ... "); flush(stderr); r = f(); println(stderr, "done"); r)  #hide
if rerun || !isfile(dos_file)                                                       #hide
    run_rewl_sunny(); run_rewl_mcx()                                               # warmup (compile) #hide
    t_sunny  = @elapsed sunny  = runstage("Sunny native", run_rewl_sunny)         #hide
    t_mcx    = @elapsed mcx    = runstage("MCX native  ", run_rewl_mcx)           #hide

    labeled = [("Sunny", sunny), ("MCX native", mcx)]                             #hide
    if isfile(joinpath(pkgdir(MCXSpins), "data", "exact_solutions", "ising2D_$(L)x$(L).csv"))  #hide
        vex = logdos_exact_ising2D(L; format=:vector)                                           #hide
        push!(labeled, ("exact", (first.(vex), last.(vex))))                                    #hide
    end                                                                                         #hide

    names  = first.(labeled)                                                       #hide
    normed = common_logdos((c[2] for c in labeled)...)                             #hide
    Egrid  = sort(unique(reduce(vcat, [E for (E, _) in normed])))                  #hide
    pos    = Dict(e => i for (i, e) in enumerate(Egrid))                           #hide
    dosmat = fill(NaN, length(Egrid), length(names))                              #hide
    for (j, (E, p)) in enumerate(normed), k in eachindex(E)                        #hide
        dosmat[pos[E[k]], j] = p[k]                                                #hide
    end                                                                           #hide

    timemat = ["Sunny native" t_sunny  1.0                                        #hide
               "MCX native"   t_mcx    t_sunny / t_mcx]                           #hide

    mkpath(datadir)                                                                          #hide
    writedlm(dos_file,    [permutedims(["E"; names]); hcat(Egrid, dosmat)], '\t')            #hide
    writedlm(timing_file, [["implementation" "time" "speedup"]; timemat], '\t')             #hide
else                                                                                #hide
    println(stderr, "loaded precomputed results from $(relpath(dos_file)) (pass --rerun to recompute)")  #src
end                                                                                 #hide

# The two implementations, timed side by side; `speedup` is relative to the Sunny-native run.

timedata = readdlm(timing_file, '\t'; header=true)[1]                                             #hide
## echo setup + timings to the terminal (the Markdown table below is for the rendered docs)       #hide
println("\nReplica-Exchange Wang-Landau: 2D Ising, L=$L, n_wins=$n_wins  (threads=$(Threads.nthreads()))")  #hide
println(@sprintf("overlap=%.2f  n_iters=%d  hcheck_interval=%d  exch_interval=%d  flatness=%.2f", #hide
                 win_overlap, n_iters, hcheck_interval, exch_interval, flatness_p))               #hide
println(@sprintf("%-14s %10s %9s", "implementation", "time [s]", "speedup"))                      #hide
for r in axes(timedata, 1)                                                                        #hide
    println(@sprintf("%-14s %10.3f %8.2f×", timedata[r, 1], timedata[r, 2], timedata[r, 3]))      #hide
end                                                                                               #hide
io = IOBuffer()                                                                                    #hide
println(io, "| implementation | time [s] | speedup |")                                            #hide
println(io, "|---|---:|---:|")                                                                     #hide
for r in axes(timedata, 1)                                                                         #hide
    println(io, @sprintf("| %s | %.3f | %.2f× |", timedata[r, 1], timedata[r, 2], timedata[r, 3]))  #hide
end                                                                                                #hide
Markdown.parse(String(take!(io)))                                                                 #hide

# The merged log-density of states against the exact Beale reference — anchored to zero at the
# ground-state energy, they overlap where each curve has support.

dosdata, doshdr = readdlm(dos_file, '\t'; header=true)                                          #hide
E = dosdata[:, 1]                                                                               #hide
plt = plot(; xlabel="E", ylabel="ln g(E)", title="2D Ising REWL, L=$L")                         #hide
for j in 2:size(dosdata, 2)                                                                     #hide
    plot!(plt, E, dosdata[:, j]; label=doshdr[j], lw=2,                                         #hide
          ls=(doshdr[j] == "exact" ? :dash : :solid), lc=(doshdr[j] == "exact" ? :black : :auto))  #hide
end                                                                                             #hide
plt                                                                                             #hide
