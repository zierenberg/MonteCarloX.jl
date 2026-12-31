using MonteCarloX
using Random
using Test
using MPI
using StatsBase: coef, mean, var
using LinearAlgebra: LinearAlgebra

function _ensure_mpi_init()
    MPI.Initialized() || MPI.Init()
    return nothing
end

_mh(seed, β) = MetropolisSampler(MersenneTwister(seed), BoltzmannEnsemble(β = β))
_muca(seed, bins) = MetropolisSampler(MersenneTwister(seed), MulticanonicalEnsemble(bins))

# A stand-in system: just a coordinate the exchange can read.
mutable struct Coord
    x :: Float64
end

# The backend counts RANKS, the population counts MEMBERS, and `distribute` maps one onto the
# other. The block partition is pure arithmetic, so it is checked for shapes no single-process
# test could otherwise reach.
function test_distribute()
    @test distribute(7, ThreadsBackend()) == 1:7

    for n in 1:13, p in 1:min(n, 6)
        blocks = [MonteCarloX._members_of(n, p, r) for r in 0:(p - 1)]
        @test vcat(collect.(blocks)...) == collect(1:n)
        @test maximum(length.(blocks)) - minimum(length.(blocks)) <= 1
    end

    # Ownership comes from the gathered per-rank counts, so it holds for any split, balanced or
    # not, including a rank that contributed nothing.
    for counts in ([3], [2, 2], [3, 2, 2], [1, 0, 2], [4, 1])
        bounds = pushfirst!(cumsum(counts), 0)
        blocks = [(bounds[r + 1] + 1):bounds[r + 2] for r in 0:(length(counts) - 1)]
        @test all(i -> i in blocks[MonteCarloX._rank_at(bounds, i) + 1], 1:last(bounds))
    end

    _ensure_mpi_init()
    mb = MPIBackend(MPI.COMM_WORLD)
    @test distribute(4, mb) == 1:4
    threw = try; distribute(0, mb); false; catch e; e isa ArgumentError; end
    @test threw
end

function test_population_construction()
    tb = ThreadsBackend()
    smps = [_mh(1, 1.0), _mh(2, 0.5)]
    syss = [Coord(0.0), Coord(1.0)]

    pop = Population(tb, smps, syss)
    @test size(pop) == 2
    @test members(pop) == 1:2
    @test samplers(pop)[1] === smps[1]
    @test systems(pop)[2] === syss[2]

    threw = try; Population(tb, smps, [Coord(0.0)]); false; catch e; e isa ArgumentError; end
    @test threw

    # a population can carry no systems at all
    bare = Population(tb, smps)
    @test systems(bare) === nothing

    # more members than threads is ordinary, not an error
    many = Population(tb, [_mh(i, 1.0) for i in 1:(2 * Threads.nthreads() + 3)])
    @test size(many) == 2 * Threads.nthreads() + 3

    # the factory builds from the GLOBAL index, in order
    seen = Int[]
    fac = Population(tb, 2) do i
        push!(seen, i)
        (_mh(10 + i, 1.0), Coord(float(i)))
    end
    @test seen == [1, 2]
    @test systems(fac)[2].x == 2.0
end

function test_with_parallel_and_on_root()
    tb = ThreadsBackend()
    smps = [_mh(i, 1.0) for i in 1:3]
    syss = [Coord(float(i)) for i in 1:3]
    pop = Population(tb, smps, syss)

    got = zeros(Int, 3)
    with_parallel(pop) do i, sys, sampler
        got[i] = Int(sys.x)
    end
    @test got == [1, 2, 3]

    bare = Population(tb, smps)
    seen = zeros(Int, 3)
    with_parallel(bare) do i, sampler
        seen[i] = i
    end
    @test seen == [1, 2, 3]

    root = Ref(0)
    on_root(pop) do i, sys, sampler
        root[] = i
    end
    @test root[] == 1
end

# The collectives have ONE contract on every backend: mutate the destination, return it. The
# old `merge!(values, op, pc)` returned a reduction under Threads and mutated under MPI, so no
# call site was portable — this asserts the single contract instead.
function test_collectives_contract()
    bins = 0.0:1.0:4.0
    smps = [_muca(1, bins), _muca(2, bins)]
    pop = Population(ThreadsBackend(), smps)

    values(MonteCarloX.histogram(logweight(smps[1])))[:] = [1.0, 2.0, 3.0, 4.0]
    values(MonteCarloX.histogram(logweight(smps[2])))[:] = [4.0, 3.0, 2.0, 1.0]

    returned = reduce_to_root!(pop, MonteCarloX.histogram)
    root = values(MonteCarloX.histogram(logweight(smps[1])))
    @test root == [5.0, 5.0, 5.0, 5.0]
    @test returned === root
    @test values(MonteCarloX.histogram(logweight(smps[2]))) == [4.0, 3.0, 2.0, 1.0]

    values(logweight(smps[1]))[:] = [9.0, 9.0, 9.0, 9.0]
    returned = broadcast_from_root!(pop, logweight)
    @test values(logweight(smps[2])) == [9.0, 9.0, 9.0, 9.0]
    @test returned === values(logweight(smps[1]))

    lw1, lw2 = logweight(smps[1]), logweight(smps[2])
    empty!(MonteCarloX.histogram(lw1))
    empty!(MonteCarloX.histogram(lw2))
    record!(lw2, 2.5)
    reset!(lw2)
    record!(lw1, 0.5)
    merge_statistics!(pop)
    @test sampled(lw1) == Bool[1, 0, 1, 0]
    @test sampled(lw2) == Bool[0, 0, 1, 0]
end

function test_exchange()
    n = 4
    betas = collect(range(0.8, 0.2; length=n))
    smps = [_mh(100 + i, betas[i]) for i in 1:n]
    syss = [Coord(-float(i)) for i in 1:n]
    pop = Population(ThreadsBackend(), smps, syss)

    @test indices(pop) == collect(1:n)
    @test all(iszero, exchange_statistics(pop).acceptance)
    for _ in 1:50
        exchange!(pop, s -> s.x)
    end
    @test sort(indices(pop)) == collect(1:n)
    stats = exchange_statistics(pop)
    @test length(stats.acceptance) == n - 1
    @test sum(stats.attempts) > 0
    @test all(stats.accepted .<= stats.attempts)

    stats.attempts[1] = -999
    @test exchange_statistics(pop).attempts[1] != -999

    pooled = exchange_statistics(pop; pooled = true)
    stats = exchange_statistics(pop)
    @test pooled.attempts == stats.attempts && pooled.accepted == stats.accepted
    @test pooled.acceptance ==
          [s > 0 ? a / s : 0.0 for (s, a) in zip(pooled.attempts, pooled.accepted)]

    # every member still holds one of the original log-weights, just possibly another rung
    held = sort([coef(logweight(a)) for a in samplers(pop)])
    @test held == sort([-b for b in betas])

    reset!(pop)
    @test indices(pop) == collect(1:n) && all(iszero, exchange_statistics(pop).attempts)

    threw = try; exchange!(pop, s -> s.x; move=:nonsense); false; catch e; e isa ArgumentError; end
    @test threw
end

# move = :systems is the other convention: systems travel, each member keeps its weight,
# so the schedule permutation must stay the identity.
function test_exchange_systems()
    n = 4
    betas = collect(range(0.8, 0.2; length=n))
    smps = [_mh(200 + i, betas[i]) for i in 1:n]
    syss = [Coord(-float(i)) for i in 1:n]
    pop = Population(ThreadsBackend(), smps, syss)

    for _ in 1:20
        exchange!(pop, s -> s.x; move=:systems)
    end
    @test indices(pop) == collect(1:n)
    @test sort([coef(logweight(a)) for a in samplers(pop)]) == sort([-b for b in betas])
    @test sort([s.x for s in systems(pop)]) == sort([-float(i) for i in 1:n])
    @test sum(exchange_statistics(pop).attempts) > 0
end

function test_exchange_systems_with_composite_logweights()
    bins = 0.0:1.0:3.0
    h1 = BinnedLogWeight(:H, BinnedObject(bins, 0.0))
    h2 = BinnedLogWeight(:H, BinnedObject(bins, 0.0))
    values(h1)[1:2] .= (1.0, 2.0)
    values(h2)[1:2] .= (3.0, 4.0)
    lw1 = LinearLogWeight(:E, -1.0) + h1
    lw2 = LinearLogWeight(:E, -0.5) + h2
    smps = [
        MetropolisSampler(MersenneTwister(1), lw1),
        MetropolisSampler(MersenneTwister(2), lw2),
    ]
    syss = [Coord(2.0), Coord(1.0)]
    pop = Population(ThreadsBackend(), smps, syss)

    @test logweight(lw1, (E=2.0, H=0.5)) == -1.0
    exchange!(pop, c -> (E=c.x, H=0.5); move=:systems)

    @test logweight(smps[1]) === lw1
    @test logweight(smps[2]) === lw2
    @test systems(pop)[1].x == 1.0
    @test systems(pop)[2].x == 2.0
end

# A measurement that belongs to a schedule position rather than to a member: record the index
# alongside the value, gather, then group. Forgetting the gather leaves empty traces rather than
# a plausible wrong average.
function test_trace_grouping()
    n = 4
    smps = [_mh(300 + i, 0.1 * i) for i in 1:n]
    syss = [Coord(float(i)) for i in 1:n]
    pop = Population(ThreadsBackend(), smps, syss)

    obs = [Measurements((x = s -> s.x,)) for _ in 1:size(pop)]
    for _ in 1:10
        with_parallel(pop) do i, sys, sampler
            measure!(obs[i], sys; label = indices(pop)[i])
        end
        exchange!(pop, s -> s.x)
    end

    sorted = sort_samples(gather_to_root(pop, [(labels(o), data(o, :x)) for o in obs]),
                          size(pop))
    @test length(sorted) == n
    @test sum(length, sorted) == 10 * n

    # grouped traces compose with fit to give the histograms wham consumes
    hists = [fit(BinnedObject, g, 0.0:1.0:3.0)
             for g in sort_samples([([1, 2, 1, 3, 1], [0.5, 1.5, 0.5, 2.5, 9.9])], 3)]
    @test values(hists[1]) == [2, 0, 0]
    @test values(hists[2]) == [0, 1, 0] && values(hists[3]) == [0, 0, 1]
    @test sum(sum(values(h)) for h in hists) == 4
end

# `combine` folds the per-member results and reduces across workers: a convergence loop that
# broke on one worker's members alone would stop early under MPI.
function test_with_parallel_combine()
    smps = [_mh(i, 0.1 * i) for i in 1:4]
    syss = [Coord(float(i)) for i in 1:4]
    pop = Population(ThreadsBackend(), smps, syss)

    @test with_parallel((m, sys, sampler) -> sys.x > 0, pop; combine = &)
    @test !with_parallel((m, sys, sampler) -> sys.x > 2, pop; combine = &)
    @test with_parallel((m, sys, sampler) -> sys.x, pop; combine = +) == 10.0
    @test with_parallel((m, sys, sampler) -> sys.x, pop) === nothing

    seen = Int[]
    with_parallel(pop; combine = &) do m, sys, sampler
        push!(seen, m); true
    end
    @test sort(seen) == collect(1:4)
end

# One log-density out of members that each learned a slice of the spectrum. The members here are
# handed an exact answer, so the solve must reproduce it to numerical precision.
function test_wham_population()
    spectrum = -20:2:20
    lng(e) = -0.004 * e^2
    wins = split_domain(spectrum, 3, 0.5)
    smps = [MetropolisSampler(MersenneTwister(w),
                WangLandauEnsemble(wins[w]; boundary = NegInfBoundary())) for w in 1:3]
    pop = Population(ThreadsBackend(), smps)

    for (w, sampler) in enumerate(smps)
        for e in wins[w]
            logweight(sampler)[e] = -lng(e)
            MonteCarloX.histogram(logweight(sampler))[e] = 1000.0
        end
    end

    hs = gather_to_root(pop, [MonteCarloX.histogram(s) for s in samplers(pop)])
    ws = gather_to_root(pop, [logweight(s) for s in samplers(pop)])
    x, log_g = wham(hs, ws)
    @test length(x) == length(spectrum)
    truth = lng.(x) .- minimum(lng.(x))
    @test maximum(abs.(log_g .- truth)) < 1e-8
end

# `rank` is a method of LinearAlgebra's generic, not a MonteCarloX-owned one, so a worker
# index and a matrix rank coexist under one name and `using MonteCarloX, LinearAlgebra`
# leaves it bound. Dispatch separates them; the types are disjoint.
function test_rank_extends_linearalgebra()
    @test MonteCarloX.rank === LinearAlgebra.rank
    @test rank(ThreadsBackend()) == 0
    @test rank([1.0 2.0; 2.0 4.0]) == 1
end

function test_collectives_composite()
    bins = 0.0:1.0:3.0
    smps = [MetropolisSampler(MersenneTwister(100 + i),
                              BoltzmannEnsemble(:E; β = 1.0) + MulticanonicalEnsemble(:M2, bins))
            for i in 1:2]
    pop = Population(ThreadsBackend(), smps)

    values(MonteCarloX.histogram(smps[1]))[:] = [1.0, 2.0, 3.0]
    values(MonteCarloX.histogram(smps[2]))[:] = [3.0, 2.0, 1.0]
    merge_statistics!(pop)
    @test values(MonteCarloX.histogram(smps[1])) == [4.0, 4.0, 4.0]
    @test values(MonteCarloX.histogram(smps[2])) == [3.0, 2.0, 1.0]

    adaptive = MonteCarloX._adaptive_logweight.(smps)
    values(adaptive[1])[:] = [7.0, 8.0, 9.0]
    distribute_logweight!(pop)
    @test values(adaptive[2]) == [7.0, 8.0, 9.0]
end

# Systematic resampling places R equally spaced positions on the cumulative distribution, so the
# offspring counts are fixed by the weights up to one uniform draw.
function test_resample_plan()
    # equal weights: every member survives exactly once, whatever the draw, and Z is unchanged
    for u in (0.0, 0.3, 0.999)
        delta, src = MonteCarloX._resample_plan(zeros(8), u)
        @test src == collect(1:8)
        @test delta == 0.0
    end

    # one member carries everything: it takes the whole population
    delta, src = MonteCarloX._resample_plan([0.0, -Inf, -Inf, -Inf], 0.5)
    @test src == fill(1, 4)
    @test delta ≈ log(1 / 4)

    # the increment is logsumexp - log(R), independent of the draw
    w = [0.5, -1.0, 2.0, 0.25]
    expected = log(sum(exp, w)) - log(4)
    for u in (0.0, 0.5, 0.9)
        @test MonteCarloX._resample_plan(w, u)[1] ≈ expected
    end

    # offspring always number R and only name real members
    for _ in 1:50
        logw = randn(MersenneTwister(rand(UInt32)), 16)
        _, s = MonteCarloX._resample_plan(logw, rand())
        @test length(s) == 16
        @test all(i -> 1 <= i <= 16, s)
    end

    @test_throws ArgumentError MonteCarloX._resample_plan(fill(-Inf, 4), 0.5)
end

function test_resample()
    pop = Population(ThreadsBackend(), [_mh(10 + i, 1.0) for i in 1:6],
                     [Coord(float(i)) for i in 1:6])

    # equal weights leave the coordinates alone, and report no free-energy change
    @test resample!(pop, zeros(6)) == 0.0
    @test [s.x for s in systems(pop)] == collect(1.0:6.0)

    # all weight on member 3: every member ends up holding a copy of its coordinate
    delta = resample!(pop, [-Inf, -Inf, 0.0, -Inf, -Inf, -Inf])
    @test delta ≈ log(1 / 6)
    @test [s.x for s in systems(pop)] == fill(3.0, 6)
    @test size(pop) == 6

    # the copies are independent objects, not six aliases of one system
    systems(pop)[1].x = 99.0
    @test [s.x for s in systems(pop)][2:end] == fill(3.0, 5)

    # samplers stay put, so duplicated members keep distinct streams
    @test length(unique(rand(a.rng) for a in samplers(pop))) == 6

    @test_throws ArgumentError resample!(pop, zeros(5))
    @test_throws ArgumentError resample!(Population(ThreadsBackend(), [_mh(1, 1.0)]), [0.0])
end

# Population annealing on E(x) = x^2/2 over [-L, L], where Z(beta) is known in closed form, so the
# accumulated increments can be checked against the exact free energy rather than against itself.
function test_population_annealing()
    L = 5.0
    energy(c) = c.x^2 / 2
    betas = range(0.0, 1.0; length = 60)

    pop = Population(ThreadsBackend(), 400) do i
        rng = MersenneTwister(4000 + i)
        (MetropolisSampler(rng, BoltzmannEnsemble(β = 0.0)), Coord(L * (2rand(rng) - 1)))
    end

    logZ = log(2L)                                   # Z(0) is the box itself
    for k in 1:(length(betas) - 1)
        dbeta = betas[k + 1] - betas[k]
        logZ += resample!(pop, [-dbeta * energy(s) for s in systems(pop)])
        with_parallel(pop) do _, sys, sampler
            sampler.logweight = BoltzmannEnsemble(β = betas[k + 1])
            for _ in 1:30
                xp = sys.x + 0.5 * randn(sampler.rng)
                abs(xp) <= L || continue
                accept!(sampler, energy(sys) => xp^2 / 2) && (sys.x = xp)
            end
        end
    end

    # Z(1) = sqrt(2pi) * erf(L/sqrt(2)), and erf(5/sqrt(2)) = 1 to seven digits
    exact = log(sqrt(2π))
    @test isapprox(logZ, exact; atol = 0.10)

    # and the final population is the beta = 1 Gaussian, truncated far out: var(x) = 1
    xs = [s.x for s in systems(pop)]
    @test isapprox(var(xs), 1.0; atol = 0.25)
    @test isapprox(mean(xs), 0.0; atol = 0.25)
end

@testset "Populations" begin
    test_distribute()
    test_population_construction()
    test_with_parallel_and_on_root()
    test_collectives_contract()
    test_collectives_composite()
    test_exchange()
    test_exchange_systems()
    test_exchange_systems_with_composite_logweights()
    test_trace_grouping()
    test_with_parallel_combine()
    test_wham_population()
    test_rank_extends_linearalgebra()
    test_resample_plan()
    test_resample()
    test_population_annealing()
end
