using MonteCarloX
using Test
using StatsBase
using Random

struct UnsupportedContainer end

function test_measurement_constructors()
    # Measurement from pair
    m = Measurement((s -> s^2) => Float64[])
    @test m isa Measurement
    measure!(m, 3.0)
    @test m.data == [9.0]

    # Measurements from pairs + interval
    m_interval = Measurements((x = (s -> s), y = (s -> 2s));
        interval = 0.5,
    )
    @test m_interval.schedule isa IntervalSchedule
    @test m_interval.schedule.interval == 0.5
    @test m_interval.schedule._checkpoint == 0.0
    @test haskey(m_interval.measurements, :x)
    @test haskey(m_interval.measurements, :y)

    # Measurements from pairs + preallocated times (verifies sorting)
    m_pre = Measurements((x = (s -> s),), [3, 1, 2])
    @test m_pre.schedule isa TimedSchedule
    @test m_pre.schedule.times == [1.0, 2.0, 3.0]
    @test m_pre.schedule.checkpoint_idx == 1
end

function test_measurements_interval_behavior()
    m = Measurements((x = (s -> s),),
        interval = 1.0,
    )

    measure!(m, 5.0, -0.1)
    @test isempty(m[:x].data)
    @test m.schedule._checkpoint == 0.0

    measure!(m, 7.0, 0.0)
    @test m[:x].data == [7.0]
    @test m.schedule._checkpoint == 1.0

    measure!(m, 9.0, 3.5)
    @test m[:x].data == [7.0, 9.0]
    @test m.schedule._checkpoint == 2.0

    @test is_complete(m) == false
end

function test_measurements_preallocated_behavior()
    m = Measurements((x = (s -> s), y = (s -> 2s)),
        [1.0, 2.0, 3.0]
    )

    # accessors
    @test times(m) == [1.0, 2.0, 3.0]
    @test is_complete(m) == false

    # event skipping: t=2.5 covers checkpoints 1 and 2
    measure!(m, 7.0, 2.5)
    @test m.schedule.checkpoint_idx == 3
    @test m[:x].data == [7.0, 7.0]
    @test m[:y].data == [14.0, 14.0]
    @test data(m, :x) == [7.0, 7.0]

    # final checkpoint
    measure!(m, 9.0, 10.0)
    @test m[:x].data == [7.0, 7.0, 9.0]
    @test is_complete(m) == true

    # no append after completion
    measure!(m, 11.0, 20.0)
    @test m[:x].data == [7.0, 7.0, 9.0]

    # The measurement set is fixed at construction: a NamedTuple of CONCRETE Measurements,
    # which is what makes a tick statically dispatched. `setindex!` is deliberately gone — that
    # immutability is the thing being bought.
    @test m.measurements isa NamedTuple
    @test isconcretetype(typeof(m[:x]))
    @test !hasmethod(setindex!, Tuple{typeof(m),Measurement,Symbol})

    # The payoff: with a histogram sink (which never grows) a tick allocates nothing. Held by a
    # Dict{Symbol,Measurement} the values are type-erased and every tick boxes instead.
    mh = Measurements((h = (s -> s) => fit(Histogram, Float64[], 0:1.0:10),); interval = 1.0)
    measure!(mh, 5.0, 1.0)
    allocs = @allocated measure!(mh, 5.0, 2.0)
    @test allocs == 0
end

function test_measurements_reset()
    # single Measurement: vector
    m_vec = Measurement((s -> s), Float64[])
    measure!(m_vec, 1.0)
    measure!(m_vec, 2.0)
    reset!(m_vec)
    @test isempty(m_vec.data)

    # single Measurement: histogram
    bins = 0.0:1.0:4.0
    hist = fit(Histogram, [0.2, 1.4, 2.6], bins)
    m_hist = Measurement((s -> s), hist)
    reset!(m_hist)
    @test all(iszero, m_hist.data.weights)

    # Measurements with interval schedule
    m_interval = Measurements((x = (s -> s), h = (s -> Int(s)) => fit(Histogram, Int[], 0:1:4)),
        interval=1.0,
    )
    measure!(m_interval, 1.0, 0.0)
    measure!(m_interval, 2.0, 1.0)
    reset!(m_interval)
    @test m_interval.schedule._checkpoint == 0.0
    @test isempty(m_interval[:x].data)
    @test all(iszero, m_interval[:h].data.weights)

    # Measurements with preallocated schedule
    m_pre = Measurements((x = (s -> s),),
        [1.0, 2.0],
    )
    measure!(m_pre, 7.0, 5.0)
    reset!(m_pre)
    @test m_pre.schedule.checkpoint_idx == 1
    @test isempty(m_pre[:x].data)

    # unsupported container type
    m_bad = Measurement((s -> s), UnsupportedContainer())
    threw = try; reset!(m_bad); false; catch err; err isa ArgumentError; end
    @test threw
end

function test_autocorrelation_time_estimator()
    @test autocorrelation_time(fill(1.0, 64)) == 0.5
    @test autocorrelation_time(fill(1.0, 64)) == 0.5

    rng = MersenneTwister(123)

    white = randn(rng, 4_000)
    tau_white = autocorrelation_time(white)
    @test 0.5 <= tau_white <= 2.0

    phi = 0.8
    n = 6_000
    ar = Vector{Float64}(undef, n)
    ar[1] = randn(rng)
    noise_scale = sqrt(1 - phi^2)
    @inbounds for t in 2:n
        ar[t] = phi * ar[t - 1] + noise_scale * randn(rng)
    end

    tau_ar = autocorrelation_time(ar)
    @test 2.5 <= tau_ar <= 7.0

    tau_capped = autocorrelation_time(ar; max_lag=50)
    @test isfinite(tau_capped)
    @test tau_capped >= 0.5

    threw = try; autocorrelation_time(randn(rng, 20); max_lag=11); false
    catch err; err isa ArgumentError; end
    @test threw

    tau_batch = autocorrelation_time([randn(rng, 20)]; min_points=2, max_lag=0)
    @test length(tau_batch) == 1
    @test isnan(tau_batch[1])
end


# The labelled path the parallel-tempering examples use: one `Measurements` per source, each
# labelled with the rung it currently sits on, regrouped afterwards. The labels must follow the
# data even as the sources trade rungs mid-run, which is the whole point of recording them on
# the same schedule tick.
function test_labelled_grouping()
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
    @test all(sort(grouped[k]) == sort(expected[k]) for k in 1:n)
    @test sum(length, grouped) == 6n
    @test all(length(labels(o)) == length(data(o, :x)) for o in obs)

    # unlabelled data has no label column, so grouping it is caught rather than mis-grouped
    bare = Measurements((x = (s -> s),))
    measure!(bare, 1.0)
    @test isempty(labels(bare))
    threw = try
        sort_samples(bare, :x, 1); false
    catch e
        e isa DimensionMismatch
    end
    @test threw

    # a label need not be a position: any unique identifier groups into a dictionary
    sym = Measurements((x = (s -> s),); labeltype = Symbol)
    for (t, k) in enumerate((:a, :b, :a)); measure!(sym, Float64(t); label = k); end
    @test sort_samples(sym, :x) == Dict(:a => [1.0, 3.0], :b => [2.0])

    # integer labels are positions, so they stay dense without `n`, inferred as the largest seen
    inferred = sort_samples([([2, 1, 2], [5.0, 4.0, 6.0])])
    @test inferred == [[4.0], [5.0, 6.0]]
    # the inferred n spans every trace, not just the first: rung 4 appears only in the last
    spanning = sort_samples([([1, 2], [1.0, 2.0]), ([3], [3.0]), ([4, 1], [4.0, 5.0])])
    @test spanning == [[1.0, 5.0], [2.0], [3.0], [4.0]]
    @test sort_samples([(Int[], Float64[])]) == Vector{Float64}[]
    @test length(sort_samples([([1, 2], [1.0, 2.0])], 4)) == 4
end

# No interval and no times: plain sequential recording, which needs no clock at all.
function test_always_schedule()
    m = Measurements((x = (s -> s), y = (s -> 2s)))
    @test m.schedule isa AlwaysSchedule
    for v in (1.0, 2.0, 3.0); measure!(m, v); end
    @test data(m, :x) == [1.0, 2.0, 3.0]
    @test data(m, :y) == [2.0, 4.0, 6.0]
    @test is_complete(m) == false

    # passing a time to a schedule that has none is an error, not a silently ignored argument
    threw = try; measure!(m, 1.0, 99.0); false; catch e; e isa ArgumentError; end
    @test threw

    reset!(m)
    @test isempty(data(m, :x))
end

@testset "Measurements" begin
    @testset "constructors" begin
        test_measurement_constructors()
    end
    @testset "interval behavior" begin
        test_measurements_interval_behavior()
    end
    @testset "preallocated behavior" begin
        test_measurements_preallocated_behavior()
    end
    @testset "reset!" begin
        test_measurements_reset()
    end
    @testset "sequential recording" begin
        test_always_schedule()
    end
    @testset "labelled grouping" begin
        test_labelled_grouping()
    end
    @testset "autocorrelation_time estimator" begin
        test_autocorrelation_time_estimator()
    end
end
