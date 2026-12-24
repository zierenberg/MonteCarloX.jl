using MonteCarloX
using Test
using StatsBase
using Random

struct UnsupportedContainer end

function test_measurement_constructors()
    pass = true

    # Measurement from pair
    m = Measurement((s -> s^2) => Float64[])
    pass &= check(m isa Measurement, "Measurement from pair\n")
    measure!(m, 3.0)
    pass &= check(m.data == [9.0], "measure! applies observable\n")

    # Measurements from pairs + interval
    m_interval = Measurements((x = (s -> s), y = (s -> 2s));
        interval = 0.5,
    )
    pass &= check(m_interval.schedule isa IntervalSchedule, "IntervalSchedule\n")
    pass &= check(m_interval.schedule.interval == 0.5, "interval == 0.5\n")
    pass &= check(m_interval.schedule._checkpoint == 0.0, "checkpoint == 0.0\n")
    pass &= check(haskey(m_interval.measurements, :x), "has :x\n")
    pass &= check(haskey(m_interval.measurements, :y), "has :y\n")

    # Measurements from pairs + preallocated times (verifies sorting)
    m_pre = Measurements((x = (s -> s),), [3, 1, 2])
    pass &= check(m_pre.schedule isa TimedSchedule, "TimedSchedule\n")
    pass &= check(m_pre.schedule.times == [1.0, 2.0, 3.0], "times sorted\n")
    pass &= check(m_pre.schedule.checkpoint_idx == 1, "checkpoint_idx == 1\n")

    return pass
end

function test_measurements_interval_behavior()
    m = Measurements((x = (s -> s),),
        interval = 1.0,
    )

    pass = true

    measure!(m, 5.0, -0.1)
    pass &= check(isempty(m[:x].data), "below first checkpoint: no measurement\n")
    pass &= check(m.schedule._checkpoint == 0.0, "checkpoint unchanged\n")

    measure!(m, 7.0, 0.0)
    pass &= check(m[:x].data == [7.0], "at checkpoint: one measurement\n")
    pass &= check(m.schedule._checkpoint == 1.0, "checkpoint advanced\n")

    measure!(m, 9.0, 3.5)
    pass &= check(m[:x].data == [7.0, 9.0], "jump: still one measurement per call\n")
    pass &= check(m.schedule._checkpoint == 2.0, "checkpoint advanced after jump\n")

    pass &= check(is_complete(m) == false, "interval schedule never complete\n")

    return pass
end

function test_measurements_preallocated_behavior()
    m = Measurements((x = (s -> s), y = (s -> 2s)),
        [1.0, 2.0, 3.0]
    )

    pass = true

    # accessors
    pass &= check(times(m) == [1.0, 2.0, 3.0], "times accessor\n")
    pass &= check(is_complete(m) == false, "not complete initially\n")

    # event skipping: t=2.5 covers checkpoints 1 and 2
    measure!(m, 7.0, 2.5)
    pass &= check(m.schedule.checkpoint_idx == 3, "skipped to checkpoint 3\n")
    pass &= check(m[:x].data == [7.0, 7.0], "x: two measurements from skip\n")
    pass &= check(m[:y].data == [14.0, 14.0], "y: two measurements from skip\n")
    pass &= check(data(m, :x) == [7.0, 7.0], "data accessor\n")

    # final checkpoint
    measure!(m, 9.0, 10.0)
    pass &= check(m[:x].data == [7.0, 7.0, 9.0], "x: three measurements\n")
    pass &= check(is_complete(m) == true, "complete after all checkpoints\n")

    # no append after completion
    measure!(m, 11.0, 20.0)
    pass &= check(m[:x].data == [7.0, 7.0, 9.0], "no append after completion\n")

    # The measurement set is fixed at construction: a NamedTuple of CONCRETE Measurements,
    # which is what makes a tick statically dispatched. `setindex!` is deliberately gone — that
    # immutability is the thing being bought.
    pass &= check(m.measurements isa NamedTuple, "measurements are a NamedTuple\n")
    pass &= check(isconcretetype(typeof(m[:x])), "each Measurement keeps its concrete type\n")
    pass &= check(!hasmethod(setindex!, Tuple{typeof(m),Measurement,Symbol}),
                  "setindex! is not supported\n")

    # The payoff: with a histogram sink (which never grows) a tick allocates nothing. Held by a
    # Dict{Symbol,Measurement} the values are type-erased and every tick boxes instead.
    mh = Measurements((h = (s -> s) => fit(Histogram, Float64[], 0:1.0:10),); interval = 1.0)
    measure!(mh, 5.0, 1.0)
    allocs = @allocated measure!(mh, 5.0, 2.0)
    pass &= check(allocs == 0, "a measurement tick allocates nothing (got $(allocs))\n")

    return pass
end

function test_measurements_reset()
    pass = true

    # single Measurement: vector
    m_vec = Measurement((s -> s), Float64[])
    measure!(m_vec, 1.0)
    measure!(m_vec, 2.0)
    reset!(m_vec)
    pass &= check(isempty(m_vec.data), "vector data cleared\n")

    # single Measurement: histogram
    bins = 0.0:1.0:4.0
    hist = fit(Histogram, [0.2, 1.4, 2.6], bins)
    m_hist = Measurement((s -> s), hist)
    reset!(m_hist)
    pass &= check(all(iszero, m_hist.data.weights), "histogram weights zeroed\n")

    # Measurements with interval schedule
    m_interval = Measurements((x = (s -> s), h = (s -> Int(s)) => fit(Histogram, Int[], 0:1:4)),
        interval=1.0,
    )
    measure!(m_interval, 1.0, 0.0)
    measure!(m_interval, 2.0, 1.0)
    reset!(m_interval)
    pass &= check(m_interval.schedule._checkpoint == 0.0, "interval checkpoint reset\n")
    pass &= check(isempty(m_interval[:x].data), "x data cleared\n")
    pass &= check(all(iszero, m_interval[:h].data.weights), "histogram weights zeroed\n")

    # Measurements with preallocated schedule
    m_pre = Measurements((x = (s -> s),),
        [1.0, 2.0],
    )
    measure!(m_pre, 7.0, 5.0)
    reset!(m_pre)
    pass &= check(m_pre.schedule.checkpoint_idx == 1, "preallocated checkpoint_idx reset\n")
    pass &= check(isempty(m_pre[:x].data), "x data cleared\n")

    # unsupported container type
    m_bad = Measurement((s -> s), UnsupportedContainer())
    threw = try; reset!(m_bad); false; catch err; err isa ArgumentError; end
    pass &= check(threw, "unsupported container throws ArgumentError\n")

    return pass
end

function test_tau_int_estimator()
    pass = true

    pass &= check(autocorrelation_time(fill(1.0, 64)) == 0.5,
                  "a constant signal has autocorrelation_time 0.5\n")
    pass &= check(autocorrelation_time(fill(1.0, 64)) == 0.5, "autocorrelation_time alias works\n")

    rng = MersenneTwister(123)

    white = randn(rng, 4_000)
    tau_white = autocorrelation_time(white)
    pass &= check(0.5 <= tau_white <= 2.0, "white noise autocorrelation_time near 0.5\n")

    phi = 0.8
    n = 6_000
    ar = Vector{Float64}(undef, n)
    ar[1] = randn(rng)
    noise_scale = sqrt(1 - phi^2)
    @inbounds for t in 2:n
        ar[t] = phi * ar[t - 1] + noise_scale * randn(rng)
    end

    tau_ar = autocorrelation_time(ar)
    pass &= check(2.5 <= tau_ar <= 7.0, "AR(1) autocorrelation_time in expected range\n")

    tau_capped = autocorrelation_time(ar; max_lag=50)
    pass &= check(isfinite(tau_capped), "capped autocorrelation_time is finite\n")
    pass &= check(tau_capped >= 0.5, "capped autocorrelation_time >= 0.5\n")

    threw = try; autocorrelation_time(randn(rng, 20); max_lag=11); false
    catch err; err isa ArgumentError; end
    pass &= check(threw, "excessive max_lag throws ArgumentError\n")

    tau_batch = autocorrelation_time([randn(rng, 20)]; min_points=2, max_lag=0)
    pass &= check(length(tau_batch) == 1, "batch returns one element\n")
    pass &= check(isnan(tau_batch[1]), "skipped batch entry is NaN\n")

    return pass
end


# The labelled path the parallel-tempering examples use: one `Measurements` per source, each
# labelled with the rung it currently sits on, regrouped afterwards. The labels must follow the
# data even as the sources trade rungs mid-run, which is the whole point of recording them on
# the same schedule tick.
function test_labelled_grouping()
    pass = true
    n = 3
    obs = [Measurements((x = (s -> s),)) for _ in 1:n]

    rung = collect(1:n)                      # source r starts on rung r, then they rotate
    expected = [Float64[] for _ in 1:n]
    for t in 1:6
        for r in 1:n
            v = 10.0 * r + t
            measure!(obs[r], v; label = rung[r])
            push!(expected[rung[r]], v)
        end
        rung = circshift(rung, 1)
    end

    grouped = sort_samples(obs, :x, n)
    pass &= check(all(sort(grouped[k]) == sort(expected[k]) for k in 1:n),
                  "labelled traces regroup onto their rungs\n")
    pass &= check(sum(length, grouped) == 6n, "every sample lands exactly once\n")
    pass &= check(all(length(labels(o)) == length(data(o, :x)) for o in obs),
                  "labels stay in step with the data\n")

    # unlabelled data has no label column, so grouping it is caught rather than mis-grouped
    bare = Measurements((x = (s -> s),))
    measure!(bare, 1.0)
    pass &= check(isempty(labels(bare)), "an unlabelled run stores no labels\n")
    threw = try
        sort_samples(bare, :x, 1); false
    catch e
        e isa DimensionMismatch
    end
    pass &= check(threw, "sort_samples rejects a missing label column\n")

    # a label need not be a position: any unique identifier groups into a dictionary
    sym = Measurements((x = (s -> s),); labeltype = Symbol)
    for (t, k) in enumerate((:a, :b, :a)); measure!(sym, Float64(t); label = k); end
    pass &= check(sort_samples(sym, :x) == Dict(:a => [1.0, 3.0], :b => [2.0]),
                  "symbol labels group into a Dict\n")

    # integer labels are positions, so they stay dense without `n`, inferred as the largest seen
    inferred = sort_samples([([2, 1, 2], [5.0, 4.0, 6.0])])
    pass &= check(inferred == [[4.0], [5.0, 6.0]], "integer labels sort dense without n\n")
    # the inferred n spans every trace, not just the first: rung 4 appears only in the last
    spanning = sort_samples([([1, 2], [1.0, 2.0]), ([3], [3.0]), ([4, 1], [4.0, 5.0])])
    pass &= check(spanning == [[1.0, 5.0], [2.0], [3.0], [4.0]],
                  "n is inferred over all traces\n")
    pass &= check(sort_samples([(Int[], Float64[])]) == Vector{Float64}[],
                  "an empty integer trace infers no sources\n")
    pass &= check(length(sort_samples([([1, 2], [1.0, 2.0])], 4)) == 4,
                  "an explicit n keeps the sources that produced nothing\n")
    return pass
end

# No interval and no times: plain sequential recording, which needs no clock at all.
function test_always_schedule()
    pass = true
    m = Measurements((x = (s -> s), y = (s -> 2s)))
    pass &= check(m.schedule isa AlwaysSchedule, "no interval gives AlwaysSchedule\n")
    for v in (1.0, 2.0, 3.0); measure!(m, v); end
    pass &= check(data(m, :x) == [1.0, 2.0, 3.0], "every call records\n")
    pass &= check(data(m, :y) == [2.0, 4.0, 6.0], "all observables record\n")
    pass &= check(is_complete(m) == false, "sequential recording is open-ended\n")

    # passing a time to a schedule that has none is an error, not a silently ignored argument
    threw = try; measure!(m, 1.0, 99.0); false; catch e; e isa ArgumentError; end
    pass &= check(threw, "a time is rejected when there is no schedule\n")

    reset!(m)
    pass &= check(isempty(data(m, :x)), "reset! clears sequential data\n")
    return pass
end

@testset "Measurements" begin
    @testset "constructors" begin
        @test test_measurement_constructors()
    end
    @testset "interval behavior" begin
        @test test_measurements_interval_behavior()
    end
    @testset "preallocated behavior" begin
        @test test_measurements_preallocated_behavior()
    end
    @testset "reset!" begin
        @test test_measurements_reset()
    end
    @testset "sequential recording" begin
        @test test_always_schedule()
    end
    @testset "labelled grouping" begin
        @test test_labelled_grouping()
    end
    @testset "autocorrelation_time estimator" begin
        @test test_tau_int_estimator()
    end
end
