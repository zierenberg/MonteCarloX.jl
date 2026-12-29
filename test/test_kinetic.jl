using MonteCarloX
using Random
using StatsBase
using Test


mutable struct ExplicitSourceTestSystem
    N::Int
end

explicit_source(::ExplicitSourceTestSystem) = [0.42, 0.40]

function test_gillespie_constructors()
    rng = MersenneTwister(42)
    sampler = KineticSampler(rng)
    sampler_default = KineticSampler(Random.default_rng())

    @test sampler.rng === rng
    @test sampler.steps == 0
    @test time(sampler) == 0.0
    @test sampler_default.rng === Random.GLOBAL_RNG
end

function test_next_time_thinning()
    rng = MersenneTwister(77)
    rate_generation = 2.0
    effective_rate = 0.5 * rate_generation
    rate = t -> effective_rate

    n_samples = 50_000
    samples = [next_time(rng, rate, rate_generation) for _ in 1:n_samples]
    mean_dt = sum(samples) / n_samples

    @test abs(mean_dt - 1 / effective_rate) < 0.03
end

function test_next_event_scalar_rates()
    rng = MersenneTwister(78)
    @test next_event(rng, 5.0) == 1
    @test total_rate(5.0) == 5.0

    # Both halves together: a scalar source has to survive a full step.
    kmc = KineticSampler(MersenneTwister(78), _ -> 5.0)
    dt, event = step!(kmc, nothing)
    @test event == 1 && dt > 0
end

function test_kmc_next_distribution()
    rng = MersenneTwister(1234)
    sampler = KineticSampler(rng)

    rates = [0.1, 0.2, 0.7]
    total_rate = sum(rates)
    n_samples = 50_000

    times = Vector{Float64}(undef, n_samples)
    counts = zeros(Int, length(rates))

    for i in 1:n_samples
        dt, event = draw!(sampler, rates)
        times[i] = dt
        counts[event] += 1
    end

    mean_dt = mean(times)
    event_probs = counts ./ n_samples

    @test abs(mean_dt - 1 / total_rate) < 0.03
    for k in 1:3
        @test abs(event_probs[k] - rates[k] / total_rate) < 0.02
    end
end

# Every rate source is the same target read through a different container, so on one seed they
# must agree to the bit -- including the Fenwick tree, whose descent has to land on the same
# index as the cumulative scan for the same uniform.
function test_kmc_next_event_handler_consistency()
    rates = [0.1, 0.2, 0.3, 0.4]
    weights = ProbabilityWeights(copy(rates))
    tree = EventRateTree(length(rates))
    for i in eachindex(rates)
        tree[i] = rates[i]
    end

    @test total_rate(tree) === total_rate(rates)

    sampler_vec = KineticSampler(MersenneTwister(2024))
    sampler_weights = KineticSampler(MersenneTwister(2024))
    sampler_tree = KineticSampler(MersenneTwister(2024))

    agree = true
    for _ in 1:100
        dt_vec, ev_vec = draw!(sampler_vec, rates)
        dt_w, ev_w = draw!(sampler_weights, weights)
        dt_tree, ev_tree = draw!(sampler_tree, tree)

        agree &= dt_vec == dt_w == dt_tree
        agree &= ev_vec == ev_w == ev_tree
    end
    @test agree
end

function test_kmc_single_rate()
    seed = 2026
    rate = 1.2
    n_samples = 1_000

    sampler = KineticSampler(MersenneTwister(seed))
    rng_naive = MersenneTwister(seed)

    matches_naive = true
    for _ in 1:n_samples
        dt, event = draw!(sampler, rate)
        matches_naive &= dt == randexp(rng_naive) / rate && event == 1
    end
    @test matches_naive

    sampler = KineticSampler(MersenneTwister(seed))
    t_new, event = step!(sampler, rate)
    @test t_new > 0 && event == 1
    @test MonteCarloX.NoSource()(rate) === rate
end

function test_kmc_advance_and_statistics()
    rates = [0.1, 0.2, 0.3]
    sampler = KineticSampler(MersenneTwister(11))

    callback_count = Ref(0)
    function modify_rates!(r, event, t)
        callback_count[] += 1
        return nothing
    end

    t_final = advance!(sampler, rates, 10.0; modify! = modify_rates!)

    @test t_final > 10.0
    @test callback_count[] == sampler.steps
    @test time(sampler) == t_final

    reset!(sampler)
    @test sampler.steps == 0
    @test time(sampler) == 0.0

    dt, event = draw!(sampler, [0.0])
    @test dt == Inf
    @test event === nothing
end

function test_advance_time_event_queue_empty()
    rng = MersenneTwister(79)
    sampler = KineticSampler(rng)
    q = EventQueue{Int}()

    t_final = advance!(sampler, q, 5.0; modify! = (_, _, _) -> nothing)

    @test t_final == Inf
    @test time(sampler) == Inf
    @test sampler.steps == 1
end

function test_advance_time_event_queue_progress()
    rng = MersenneTwister(80)
    sampler = KineticSampler(rng)
    q = EventQueue{Int}()
    push!(q, (1.0, 1))
    push!(q, (2.5, 2))

    seen = Int[]
    t_final = advance!(sampler, q, 3.0;
        observe! = (handler, event, t) -> push!(seen, event),
        modify! = (_, _, _) -> nothing)

    @test t_final == Inf
    @test time(sampler) == Inf
    @test sampler.steps == 3
    @test seen == [1, 2]
end

function test_kmc_advance_with_explicit_rates_callback()
    sys = ExplicitSourceTestSystem(10)

    sampler = KineticSampler(MersenneTwister(99), explicit_source)
    measured_N = Int[]
    modified_N_before = Int[]

    observe_cb = (state, event, t) -> push!(measured_N, state.N)
    function modify_cb(state, event, t)
        push!(modified_N_before, state.N)
        if event == 1
            state.N += 1
        elseif event == 2
            state.N = max(0, state.N - 1)
        end
        return nothing
    end

    t_final = advance!(
        sampler,
        sys,
        30.0;
        observe! = observe_cb,
        modify! = modify_cb,
    )

    @test t_final > 30.0
    @test length(measured_N) == length(modified_N_before)
    @test measured_N == modified_N_before
    @test sampler.steps == length(measured_N)
    @test time(sampler) == t_final
end

function test_step_stored_closure()
    sys = ExplicitSourceTestSystem(10)
    sampler = KineticSampler(MersenneTwister(12), explicit_source)

    t_new, event = step!(sampler, sys)

    @test t_new > 0.0
    @test event in (1, 2)
    @test sampler.steps == 1
    @test time(sampler) == t_new

    # a sampler with no source says so, naming both ways out, rather than erroring below
    bare = KineticSampler(MersenneTwister(12))
    threw = try; step!(bare, sys); false; catch err; err isa ArgumentError; end
    @test threw
end

# Thinning is the only exact way to sample a rate that varies BETWEEN events. Freezing the rate at
# the step's start -- what the removed `step!(sampler, ::Function)` did -- is correct only when the
# rate changes at events, i.e. with the state, which is why time dependence now has its own method.
function test_step_thinning()
    # a constant rate thinned against itself is the plain exponential stream
    sampler = KineticSampler(MersenneTwister(31))
    n_samples = 40_000
    total = 0.0
    fired_single = true
    for _ in 1:n_samples
        t0 = time(sampler)
        t_new, event = step!(sampler, t -> 2.0, 2.0)
        total += t_new - t0
        fired_single &= event == 1
    end
    @test fired_single
    @test abs(total / n_samples - 0.5) < 0.01

    # rejection-heavy: lambda well below the bound must still give lambda, not the bound
    sampler = KineticSampler(MersenneTwister(32))
    T = 20_000.0
    counts = zeros(Int, 2)
    while true
        t_new, event = step!(sampler, t -> [1.0, 1.0], [4.0, 4.0])
        (isnothing(event) || t_new > T) && break
        counts[event] += 1
    end
    @test all(abs.(counts .- T) .< 4 * sqrt(T))

    # a rate varying in time: expected counts are the integral of lambda, not lambda(0) * T
    sampler = KineticSampler(MersenneTwister(33))
    rates(t) = [0.6 + 0.3 * sin(t), 0.7 + 0.2 * cos(t)]
    counts = zeros(Int, 2)
    while true
        t_new, event = step!(sampler, rates, [1.0, 1.0])
        (isnothing(event) || t_new > T) && break
        counts[event] += 1
    end
    expected = [0.6, 0.7] .* T
    @test all(abs.(counts .- expected) .< 4 .* sqrt.(expected))

    # the bound governs the candidate stream, so a vanishing bound exhausts the source
    sampler = KineticSampler(MersenneTwister(34))
    @test step!(sampler, t -> [0.0, 0.0], [0.0, 0.0]) == (Inf, nothing)
    @test step!(sampler, t -> 1.0, 0.0) == (Inf, nothing)
end

function test_kmc_next_time_special_cases()
    rng = MersenneTwister(314)

    @test next_time(rng, t -> 1.0, 0.0) == Inf
    @test next_time(rng, t -> 1.0, -1.0) == Inf
end

function test_kmc_next_event_special_cases()
    # two-rate fast path (single rand, single branch — for any AbstractVector)
    rates = [0.3, 0.7]
    rng_a = MersenneTwister(19)
    rng_b = MersenneTwister(19)
    draw_ref = rand(rng_b) * (rates[1] + rates[2]) < rates[1] ? 1 : 2
    draw_two = next_event(rng_a, rates)
    @test draw_two == draw_ref

    @test next_event(MersenneTwister(20), [1.0, 0.0]) == 1
    @test next_event(MersenneTwister(21), [0.0, 1.0]) == 2
    # single rate: event 1 without consuming a draw
    rng_c = MersenneTwister(22)
    @test next_event(rng_c, [2.5]) == 1 && rand(rng_c) == rand(MersenneTwister(22))

    # an exhausted source reports itself through step!, not through a per-handler sentinel
    @test step!(KineticSampler(MersenneTwister(23)), Float64[]) == (Inf, nothing)
    @test step!(KineticSampler(MersenneTwister(24)), [0.0, 0.0]) == (Inf, nothing)
end

# A sparse rate handler is where the deleted active-mask scan went wrong: its index protocol
# could never reach the first or last slot, so a run with only the edges carrying rate walked off
# the array. The tree addresses by index, so the same cases are the ones to pin here.
function test_kmc_event_handler_edge_cases()
    rng = MersenneTwister(77)

    tree = EventRateTree(3)
    tree[1], tree[2], tree[3] = 0.2, 0.3, 0.5
    @test next_event(rng, tree) in (1, 2, 3)

    # only the LAST slot carries rate -- unreachable under the old scan
    only_last = EventRateTree(8)
    only_last[8] = 0.4
    @test all(next_event(rng, only_last) == 8 for _ in 1:50)

    # only the FIRST slot carries rate
    only_first = EventRateTree(8)
    only_first[1] = 0.4
    @test all(next_event(rng, only_first) == 1 for _ in 1:50)

    # both edges, nothing between: the scan has to cross the whole span
    edges = EventRateTree(8)
    edges[1], edges[8] = 0.5, 0.5
    drawn = [next_event(rng, edges) for _ in 1:400]
    @test Set(drawn) == Set([1, 8])
    @test abs(count(==(1), drawn) - 200) < 60

    # an emptied tree exhausts the source rather than firing a stale slot
    emptied = EventRateTree(4)
    emptied[2] = 0.7
    emptied[2] = 0.0
    @test total_rate(emptied) == 0.0
    @test step!(KineticSampler(MersenneTwister(78)), emptied) == (Inf, nothing)
end

function test_kmc_zero_rate_advance()
    sampler = KineticSampler(MersenneTwister(2029))
    seen = Any[]
    t_adv = advance!(
        sampler,
        [0.0],
        10.0;
        modify! = (_, _, _) -> nothing,
        observe! = (r, e, t) -> push!(seen, e),
    )

    @test t_adv == Inf
    @test sampler.steps == 1
    @test isempty(seen)
end

function test_kmc_time_event_handler_paths()
    queue = EventQueue{Int}(0.0)
    push!(queue, (0.3, 11))
    push!(queue, (0.9, 22))

    sampler = KineticSampler(MersenneTwister(4040))
    t1, e1 = step!(sampler, queue)
    @test isapprox(t1, 0.3; atol = 1e-12)
    @test e1 == 11
    @test isapprox(time(sampler), 0.3; atol = 1e-12)
    @test sampler.steps == 1

    t2, e2 = step!(sampler, queue)
    @test isapprox(t2, 0.9; atol = 1e-12)
    @test e2 == 22
    @test isapprox(time(sampler), 0.9; atol = 1e-12)
    @test sampler.steps == 2

    t3, e3 = step!(sampler, queue)
    @test t3 == Inf
    @test e3 === nothing
    @test isapprox(time(sampler), Inf; atol = 1e-12)
    @test sampler.steps == 3

    queue2 = EventQueue{Int}(0.0)
    push!(queue2, (1.2, 7))
    sampler2 = KineticSampler(MersenneTwister(4041))
    observed = Tuple{Int, Float64}[]

    t_final = advance!(sampler2, queue2, 10.0;
        t0 = 1.0,
        observe! = (q, e, t) -> push!(observed, (e, t)),
        modify! = (_, _, _) -> nothing)
    @test t_final == Inf
    @test sampler2.steps == 2
    @test length(observed) == 1
    @test observed[1][1] == 7
    @test isapprox(observed[1][2], 1.2; atol = 1e-12)
    @test isapprox(time(queue2), 1.2; atol = 1e-12)
end

# A system whose rates ARE its state: births at λ, each individual dying at μ, so the source has
# to be rebuilt every step. Caching it once (as `advance!` used to) freezes the death rate at its
# initial value and removes the restoring force, so the time average drifts instead of sitting at
# the exact mean λ/μ.
mutable struct BirthDeath
    n::Int
end
birth_death_rates(sys::BirthDeath) = [2.0, 0.2 * sys.n]
bd_modify!(sys::BirthDeath, event, t) = (sys.n += event == 1 ? 1 : -1; nothing)

function test_state_dependent_source()
    sys = BirthDeath(10)                       # start at the mean to skip the transient
    sampler = KineticSampler(Xoshiro(7), birth_death_rates)
    integral, t_last = Ref(0.0), Ref(0.0)
    weigh!(s, event, t) = (integral[] += s.n * (t - t_last[]); t_last[] = t; nothing)

    t_final = advance!(sampler, sys, 5_000.0; modify! = bd_modify!, observe! = weigh!)
    mean_n = integral[] / t_final

    @test sampler.steps > 10_000
    @test steps(sampler) == sampler.steps
    @test isapprox(mean_n, 10.0; atol = 0.5)

    # the same sampler refuses to step without a system, since its source reads one
    threw = try; step!(sampler); false; catch err; err isa ArgumentError; end
    @test threw

    # a scheduled event sets the clock: the queue carries absolute times, not offsets
    queue = EventQueue{Int}()
    push!(queue, (12.0, 1))
    late = KineticSampler(Xoshiro(9))
    set_time!(late, 10.0)
    t_q, ev_q = step!(late, queue)
    @test t_q == 12.0 && ev_q == 1
    @test time(late) == 12.0

    # a fixed source needs no system
    fixed = GillespieSampler(Xoshiro(8), [1.0, 2.0])
    t, event = step!(fixed)
    @test t > 0 && event in (1, 2)
end

# M/M/∞ queue: arrivals at λ, each of N customers departing at μ, so ⟨N⟩ = λ/μ exactly. Two
# reaction channels whose propensities follow the state -- the plain-vector Gillespie path, with
# no container at all, which is the baseline every event handler has to beat.
mutable struct MMInfinityQueue
    N::Int
    λ::Float64
    μ::Float64
    rates::Vector{Float64}
end
MMInfinityQueue(N, λ, μ) = MMInfinityQueue(N, λ, μ, [λ, μ * N])

function mm_modify!(sys::MMInfinityQueue, r::Int, t)
    r == 1 ? (sys.N += 1) : (sys.N -= 1)
    sys.rates[2] = sys.μ * sys.N            # updated in place: the sampler holds a reference
    return nothing
end

function test_kmc_mminfinity()
    λ, μ = 2.0, 0.25                                            # stationary ⟨N⟩ = λ/μ = 8
    sys = MMInfinityQueue(0, λ, μ)
    sampler = KineticSampler(MersenneTwister(7), sys -> sys.rates)

    advance!(sampler, sys, 50.0; modify! = mm_modify!)                        # thermalize
    acc = zeros(2)                                                   # Σ N·Δt, t_prev
    advance!(sampler, sys, 20_000.0;
             modify! = mm_modify!,
             observe! = (s, event, t) -> (acc[1] += (t - acc[2]) * s.N;
                                          acc[2] = t; nothing))

    @test abs(acc[1] / acc[2] - λ / μ) < 0.15
    @test sampler.steps > 10_000

    # the propensities follow the state, step by step
    t, event = step!(sampler, sys)
    @test event in (1, 2)
    mm_modify!(sys, event, t)
    @test total_rate(sys.rates) ≈ λ + μ * sys.N
end

@testset "Kinetic Monte Carlo" begin
    @testset "M/M/inf queue (state-dependent propensities)" begin
        test_kmc_mminfinity()
    end
    @testset "KineticSampler constructors" begin
        test_gillespie_constructors()
    end
    @testset "Core helpers" begin
        test_next_time_thinning()
        test_next_event_scalar_rates()
    end
    @testset "next distribution" begin
        test_kmc_next_distribution()
    end
    @testset "event handler consistency" begin
        test_kmc_next_event_handler_consistency()
    end
    @testset "state-dependent source" begin
        test_state_dependent_source()
    end
    @testset "single-rate" begin
        test_kmc_single_rate()
    end
    @testset "advance and statistics" begin
        test_kmc_advance_and_statistics()
    end
    @testset "advance with rate callback" begin
        test_kmc_advance_with_explicit_rates_callback()
    end
    @testset "step! with a stored closure" begin
        test_step_stored_closure()
    end
    @testset "step! with time-dependent rates (thinning)" begin
        test_step_thinning()
    end
    @testset "next_time special cases" begin
        test_kmc_next_time_special_cases()
    end
    @testset "next_event special cases" begin
        test_kmc_next_event_special_cases()
    end
    @testset "event-handler edge cases" begin
        test_kmc_event_handler_edge_cases()
    end
    @testset "zero-rate advance" begin
        test_kmc_zero_rate_advance()
    end
    @testset "time-event-handler paths" begin
        test_kmc_time_event_handler_paths()
    end
    @testset "time-event advance" begin
        test_advance_time_event_queue_empty()
        test_advance_time_event_queue_progress()
    end
end
