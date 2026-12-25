using MonteCarloX
using Random
using StatsBase
using Test

# `step!` both draws and advances; these tests want the draw alone, so start from a zeroed
# clock -- recovering dt as t - t0 would round once the clock has grown.
function draw!(sampler, source)
    set_time!(sampler, 0.0)
    return step!(sampler, source)
end


mutable struct ExplicitSourceTestSystem
    N::Int
end

explicit_source(::ExplicitSourceTestSystem) = [0.42, 0.40]

function test_gillespie_constructors()
    rng = MersenneTwister(42)
    sampler = KineticSampler(rng)
    sampler_default = KineticSampler(Random.default_rng())

    pass = true
    pass &= check(sampler.rng === rng, "rng stored\n")
    pass &= check(sampler.steps == 0, "steps == 0\n")
    pass &= check(time(sampler) == 0.0, "time == 0.0\n")
    pass &= check(sampler_default.rng === Random.GLOBAL_RNG, "default RNG\n")

    return pass
end

function test_next_time_thinning()
    rng = MersenneTwister(77)
    rate_generation = 2.0
    effective_rate = 0.5 * rate_generation
    rate = t -> effective_rate

    n_samples = 50_000
    samples = [next_time(rng, rate, rate_generation) for _ in 1:n_samples]
    mean_dt = sum(samples) / n_samples

    pass = check(abs(mean_dt - 1 / effective_rate) < 0.03, "thinning mean dt matches effective rate\n")

    return pass
end

function test_next_event_scalar_rates()
    rng = MersenneTwister(78)
    pass = check(next_event(rng, 5.0) == 1, "scalar rate returns 1\n")
    pass &= check(total_rate(5.0) == 5.0, "a single rate is its own total\n")

    # Both halves together: a scalar source has to survive a full step.
    kmc = KineticSampler(MersenneTwister(78), _ -> 5.0)
    dt, event = step!(kmc, nothing)
    pass &= check(event == 1 && dt > 0, "a scalar source steps\n")

    return pass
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

    pass = true
    pass &= check(abs(mean_dt - 1 / total_rate) < 0.03, "mean dt correct\n")
    for k in 1:3
        pass &= check(abs(event_probs[k] - rates[k] / total_rate) < 0.02, "event prob $k correct\n")
    end

    return pass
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

    pass = check(total_rate(tree) === total_rate(rates), "the tree's total matches the sum\n")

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
    pass &= check(agree, "all rate sources produce identical sequences\n")

    return pass
end

function test_kmc_single_rate()
    seed = 2026
    rate = 1.2
    n_samples = 1_000

    sampler = KineticSampler(MersenneTwister(seed))
    rng_naive = MersenneTwister(seed)

    pass = true
    for _ in 1:n_samples
        dt, event = draw!(sampler, rate)
        dt_ref = randexp(rng_naive) / rate
        pass &= dt == dt_ref
        pass &= event == 1
    end
    pass = check(pass, "single-rate matches naive randexp/rate\n")

    sampler = KineticSampler(MersenneTwister(seed))
    t_new, event = step!(sampler, rate)
    pass &= check(t_new > 0 && event == 1, "step! accepts a scalar rate\n")
    pass &= check(MonteCarloX.NoSource()(rate) === rate,
                  "a bare source passes through an empty source slot\n")

    return pass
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

    pass = true
    pass &= check(t_final > 10.0, "t_final > 10.0\n")
    pass &= check(callback_count[] == sampler.steps, "callback count == steps\n")
    pass &= check(time(sampler) == t_final, "time(sampler) == t_final\n")

    reset!(sampler)
    pass &= check(sampler.steps == 0, "steps reset\n")
    pass &= check(time(sampler) == 0.0, "time reset\n")

    dt, event = draw!(sampler, [0.0])
    pass &= check(dt == Inf, "zero rate dt == Inf\n")
    pass &= check(event === nothing, "zero rate event == nothing\n")

    return pass
end

function test_advance_time_event_queue_empty()
    rng = MersenneTwister(79)
    sampler = KineticSampler(rng)
    q = EventQueue{Int}()

    t_final = advance!(sampler, q, 5.0; modify! = (_, _, _) -> nothing)

    pass = true
    pass &= check(t_final == Inf, "empty queue t_final == Inf\n")
    pass &= check(time(sampler) == Inf, "empty queue time(sampler) == Inf\n")
    pass &= check(sampler.steps == 1, "empty queue steps == 1\n")

    return pass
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

    pass = true
    pass &= check(t_final == Inf, "queue t_final == Inf\n")
    pass &= check(time(sampler) == Inf, "queue time(sampler) == Inf\n")
    pass &= check(sampler.steps == 3, "queue steps == 3\n")
    pass &= check(seen == [1, 2], "events seen in order\n")

    return pass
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

    pass = true
    pass &= check(t_final > 30.0, "t_final > 30.0\n")
    pass &= check(length(measured_N) == length(modified_N_before), "measure and modify counts match\n")
    pass &= check(measured_N == modified_N_before, "measure before modify ordering\n")
    pass &= check(sampler.steps == length(measured_N), "steps == measure count\n")
    pass &= check(time(sampler) == t_final, "time(sampler) == t_final\n")

    return pass
end

function test_step_stored_closure()
    sys = ExplicitSourceTestSystem(10)
    sampler = KineticSampler(MersenneTwister(12), explicit_source)

    t_new, event = step!(sampler, sys)

    pass = true
    pass &= check(t_new > 0.0, "t_new > 0.0\n")
    pass &= check(event in (1, 2), "event in (1, 2)\n")
    pass &= check(sampler.steps == 1, "steps == 1\n")
    pass &= check(time(sampler) == t_new, "time(sampler) == t_new\n")

    # a sampler with no source says so, naming both ways out, rather than erroring below
    bare = KineticSampler(MersenneTwister(12))
    threw = try; step!(bare, sys); false; catch err; err isa ArgumentError; end
    pass &= check(threw, "an empty source slot refuses a system\n")

    return pass
end

# Thinning is the only exact way to sample a rate that varies BETWEEN events. Freezing the rate at
# the step's start -- what the removed `step!(sampler, ::Function)` did -- is correct only when the
# rate changes at events, i.e. with the state, which is why time dependence now has its own method.
function test_step_thinning()
    pass = true

    # a constant rate thinned against itself is the plain exponential stream
    sampler = KineticSampler(MersenneTwister(31))
    n_samples = 40_000
    total = 0.0
    for _ in 1:n_samples
        t0 = time(sampler)
        t_new, event = step!(sampler, t -> 2.0, 2.0)
        total += t_new - t0
        pass &= event == 1
    end
    pass = check(pass, "scalar thinning always fires its single channel\n")
    pass &= check(abs(total / n_samples - 0.5) < 0.01,
                  "thinned constant rate has mean dt 1/rate (got $(total / n_samples))\n")

    # rejection-heavy: lambda well below the bound must still give lambda, not the bound
    sampler = KineticSampler(MersenneTwister(32))
    T = 20_000.0
    counts = zeros(Int, 2)
    while true
        t_new, event = step!(sampler, t -> [1.0, 1.0], [4.0, 4.0])
        (isnothing(event) || t_new > T) && break
        counts[event] += 1
    end
    pass &= check(all(abs.(counts .- T) .< 4 * sqrt(T)),
                  "vector thinning under 75% rejection recovers lambda (got $counts)\n")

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
    pass &= check(all(abs.(counts .- expected) .< 4 .* sqrt.(expected)),
                  "time-dependent thinning matches the rate integral (got $counts)\n")

    # the bound governs the candidate stream, so a vanishing bound exhausts the source
    sampler = KineticSampler(MersenneTwister(34))
    pass &= check(step!(sampler, t -> [0.0, 0.0], [0.0, 0.0]) == (Inf, nothing),
                  "a zero dominating rate exhausts the source\n")
    pass &= check(step!(sampler, t -> 1.0, 0.0) == (Inf, nothing),
                  "a zero scalar bound exhausts the source\n")

    return pass
end

function test_kmc_next_time_special_cases()
    rng = MersenneTwister(314)

    pass = true
    pass &= check(next_time(rng, t -> 1.0, 0.0) == Inf, "zero generation rate -> Inf\n")
    pass &= check(next_time(rng, t -> 1.0, -1.0) == Inf, "negative generation rate -> Inf\n")

    return pass
end

function test_kmc_next_event_special_cases()
    pass = true

    # two-rate fast path (single rand, single branch — for any AbstractVector)
    rates = [0.3, 0.7]
    rng_a = MersenneTwister(19)
    rng_b = MersenneTwister(19)
    draw_ref = rand(rng_b) * (rates[1] + rates[2]) < rates[1] ? 1 : 2
    draw_two = next_event(rng_a, rates)
    pass &= check(draw_two == draw_ref, "two-rate fast path matches manual draw\n")

    pass &= check(next_event(MersenneTwister(20), [1.0, 0.0]) == 1, "two-rate deterministic event 1\n")
    pass &= check(next_event(MersenneTwister(21), [0.0, 1.0]) == 2, "two-rate deterministic event 2\n")
    # single rate: event 1 without consuming a draw
    rng_c = MersenneTwister(22)
    pass &= check(next_event(rng_c, [2.5]) == 1 && rand(rng_c) == rand(MersenneTwister(22)),
                  "single-rate event consumes no rand\n")

    # an exhausted source reports itself through step!, not through a per-handler sentinel
    pass &= check(step!(KineticSampler(MersenneTwister(23)), Float64[]) == (Inf, nothing),
                  "an empty rate vector exhausts the source\n")
    pass &= check(step!(KineticSampler(MersenneTwister(24)), [0.0, 0.0]) == (Inf, nothing),
                  "all-zero rates exhaust the source\n")

    return pass
end

# A sparse rate handler is where the deleted active-mask scan went wrong: its index protocol
# could never reach the first or last slot, so a run with only the edges carrying rate walked off
# the array. The tree addresses by index, so the same cases are the ones to pin here.
function test_kmc_event_handler_edge_cases()
    pass = true
    rng = MersenneTwister(77)

    tree = EventRateTree(3)
    tree[1], tree[2], tree[3] = 0.2, 0.3, 0.5
    pass &= check(next_event(rng, tree) in (1, 2, 3), "a full tree selects a valid event\n")

    # only the LAST slot carries rate -- unreachable under the old scan
    only_last = EventRateTree(8)
    only_last[8] = 0.4
    pass &= check(all(next_event(rng, only_last) == 8 for _ in 1:50),
                  "a tree whose only rate is the last slot always selects it\n")

    # only the FIRST slot carries rate
    only_first = EventRateTree(8)
    only_first[1] = 0.4
    pass &= check(all(next_event(rng, only_first) == 1 for _ in 1:50),
                  "a tree whose only rate is the first slot always selects it\n")

    # both edges, nothing between: the scan has to cross the whole span
    edges = EventRateTree(8)
    edges[1], edges[8] = 0.5, 0.5
    drawn = [next_event(rng, edges) for _ in 1:400]
    pass &= check(Set(drawn) == Set([1, 8]), "only the slots carrying rate ever fire\n")
    pass &= check(abs(count(==(1), drawn) - 200) < 60, "the two edge slots fire about equally\n")

    # an emptied tree exhausts the source rather than firing a stale slot
    emptied = EventRateTree(4)
    emptied[2] = 0.7
    emptied[2] = 0.0
    pass &= check(total_rate(emptied) == 0.0, "zeroing the last rate empties the tree\n")
    pass &= check(step!(KineticSampler(MersenneTwister(78)), emptied) == (Inf, nothing),
                  "an emptied tree exhausts the source\n")

    return pass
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

    pass = true
    pass &= check(t_adv == Inf, "advance! zero rate t == Inf\n")
    pass &= check(sampler.steps == 1, "advance! zero rate steps == 1\n")
    pass &= check(isempty(seen), "advance! zero rate no events measured\n")

    return pass
end

function test_kmc_time_event_handler_paths()
    pass = true

    queue = EventQueue{Int}(0.0)
    push!(queue, (0.3, 11))
    push!(queue, (0.9, 22))

    sampler = KineticSampler(MersenneTwister(4040))
    t1, e1 = step!(sampler, queue)
    pass &= check(isapprox(t1, 0.3; atol = 1e-12), "first step t == 0.3\n")
    pass &= check(e1 == 11, "first step event == 11\n")
    pass &= check(isapprox(time(sampler), 0.3; atol = 1e-12), "first step time(sampler)\n")
    pass &= check(sampler.steps == 1, "first step steps == 1\n")

    t2, e2 = step!(sampler, queue)
    pass &= check(isapprox(t2, 0.9; atol = 1e-12), "second step t == 0.9\n")
    pass &= check(e2 == 22, "second step event == 22\n")
    pass &= check(isapprox(time(sampler), 0.9; atol = 1e-12), "second step time(sampler)\n")
    pass &= check(sampler.steps == 2, "second step steps == 2\n")

    t3, e3 = step!(sampler, queue)
    pass &= check(t3 == Inf, "third step (empty) t == Inf\n")
    pass &= check(e3 === nothing, "third step (empty) event == nothing\n")
    pass &= check(isapprox(time(sampler), Inf; atol = 1e-12), "third step time(sampler) == Inf\n")
    pass &= check(sampler.steps == 3, "third step steps == 3\n")

    queue2 = EventQueue{Int}(0.0)
    push!(queue2, (1.2, 7))
    sampler2 = KineticSampler(MersenneTwister(4041))
    observed = Tuple{Int, Float64}[]

    t_final = advance!(sampler2, queue2, 10.0;
        t0 = 1.0,
        observe! = (q, e, t) -> push!(observed, (e, t)),
        modify! = (_, _, _) -> nothing)
    pass &= check(t_final == Inf, "advance queue t_final == Inf\n")
    pass &= check(sampler2.steps == 2, "advance queue steps == 2\n")
    pass &= check(length(observed) == 1, "advance queue one event observed\n")
    pass &= check(observed[1][1] == 7, "advance queue event == 7\n")
    pass &= check(isapprox(observed[1][2], 1.2; atol = 1e-12), "advance queue event time\n")
    pass &= check(isapprox(time(queue2), 1.2; atol = 1e-12), "advance queue final time\n")

    return pass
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

    pass = check(sampler.steps > 10_000, "state-dependent source keeps firing\n")
    pass &= check(steps(sampler) == sampler.steps, "steps(sampler) reads the counter\n")
    pass &= check(isapprox(mean_n, 10.0; atol = 0.5), "time-averaged n == λ/μ (got $mean_n)\n")

    # the same sampler refuses to step without a system, since its source reads one
    threw = try; step!(sampler); false; catch err; err isa ArgumentError; end
    pass &= check(threw, "a protocol-source sampler refuses a bare step!\n")

    # a scheduled event sets the clock: the queue carries absolute times, not offsets
    queue = EventQueue{Int}()
    push!(queue, (12.0, 1))
    late = KineticSampler(Xoshiro(9))
    set_time!(late, 10.0)
    t_q, ev_q = step!(late, queue)
    pass &= check(t_q == 12.0 && ev_q == 1, "a queued event lands at its scheduled time\n")
    pass &= check(time(late) == 12.0, "the sampler clock follows the queue\n")

    # a fixed source needs no system
    fixed = GillespieSampler(Xoshiro(8), [1.0, 2.0])
    t, event = step!(fixed)
    pass &= check(t > 0 && event in (1, 2), "GillespieSampler steps from its stored source\n")
    return pass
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

    pass = check(abs(acc[1] / acc[2] - λ / μ) < 0.15,
                 "time-averaged N == λ/μ (got $(acc[1] / acc[2]))\n")
    pass &= check(sampler.steps > 10_000, "the queue keeps firing\n")

    # the propensities follow the state, step by step
    t, event = step!(sampler, sys)
    pass &= check(event in (1, 2), "a channel fires\n")
    mm_modify!(sys, event, t)
    pass &= check(total_rate(sys.rates) ≈ λ + μ * sys.N, "propensities track the state\n")

    return pass
end

@testset "Kinetic Monte Carlo" begin
    @testset "M/M/inf queue (state-dependent propensities)" begin
        @test test_kmc_mminfinity()
    end
    @testset "KineticSampler constructors" begin
        @test test_gillespie_constructors()
    end
    @testset "Core helpers" begin
        @test test_next_time_thinning()
        @test test_next_event_scalar_rates()
    end
    @testset "next distribution" begin
        @test test_kmc_next_distribution()
    end
    @testset "event handler consistency" begin
        @test test_kmc_next_event_handler_consistency()
    end
    @testset "state-dependent source" begin
        @test test_state_dependent_source()
    end
    @testset "single-rate" begin
        @test test_kmc_single_rate()
    end
    @testset "advance and statistics" begin
        @test test_kmc_advance_and_statistics()
    end
    @testset "advance with rate callback" begin
        @test test_kmc_advance_with_explicit_rates_callback()
    end
    @testset "step! with a stored closure" begin
        @test test_step_stored_closure()
    end
    @testset "step! with time-dependent rates (thinning)" begin
        @test test_step_thinning()
    end
    @testset "next_time special cases" begin
        @test test_kmc_next_time_special_cases()
    end
    @testset "next_event special cases" begin
        @test test_kmc_next_event_special_cases()
    end
    @testset "event-handler edge cases" begin
        @test test_kmc_event_handler_edge_cases()
    end
    @testset "zero-rate advance" begin
        @test test_kmc_zero_rate_advance()
    end
    @testset "time-event-handler paths" begin
        @test test_kmc_time_event_handler_paths()
    end
    @testset "time-event advance" begin
        @test test_advance_time_event_queue_empty()
        @test test_advance_time_event_queue_progress()
    end
end
