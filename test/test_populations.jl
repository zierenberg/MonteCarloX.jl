using MonteCarloX
using Random
using Test
using MPI
using StatsBase: coef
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
    pass = true
    pass &= check(distribute(7, ThreadsBackend()) == 1:7, "Threads owns every member\n")

    for n in 1:13, p in 1:min(n, 6)
        blocks = [MonteCarloX._members_of(n, p, r) for r in 0:(p - 1)]
        pass &= check(vcat(collect.(blocks)...) == collect(1:n),
                      "blocks tile 1:$n over $p workers without gap or overlap\n")
        pass &= check(maximum(length.(blocks)) - minimum(length.(blocks)) <= 1,
                      "blocks of $n over $p are balanced\n")
    end

    # Ownership comes from the gathered per-rank counts, so it holds for any split, balanced or
    # not, including a rank that contributed nothing.
    for counts in ([3], [2, 2], [3, 2, 2], [1, 0, 2], [4, 1])
        bounds = pushfirst!(cumsum(counts), 0)
        blocks = [(bounds[r + 1] + 1):bounds[r + 2] for r in 0:(length(counts) - 1)]
        pass &= check(all(i -> i in blocks[MonteCarloX._rank_at(bounds, i) + 1], 1:last(bounds)),
                      "_rank_at finds the holder of every member for counts $counts\n")
    end

    _ensure_mpi_init()
    mb = MPIBackend(MPI.COMM_WORLD)
    pass &= check(distribute(4, mb) == 1:4, "one rank owns all four members\n")
    threw = try; distribute(0, mb); false; catch e; e isa ArgumentError; end
    pass &= check(threw, "fewer members than ranks is rejected\n")
    return pass
end

function test_population_construction()
    pass = true
    tb = ThreadsBackend()
    smps = [_mh(1, 1.0), _mh(2, 0.5)]
    syss = [Coord(0.0), Coord(1.0)]

    pop = Population(tb, smps, syss)
    pass &= check(size(pop) == 2, "size(pop) is the member count\n")
    pass &= check(members(pop) == 1:2, "Threads owns every member\n")
    pass &= check(samplers(pop)[1] === smps[1], "samplers are the ones given\n")
    pass &= check(systems(pop)[2] === syss[2], "systems are the ones given\n")

    threw = try; Population(tb, smps, [Coord(0.0)]); false; catch e; e isa ArgumentError; end
    pass &= check(threw, "mismatched smps/systems lengths are rejected\n")

    # a population can carry no systems at all
    bare = Population(tb, smps)
    pass &= check(systems(bare) === nothing, "systems may be absent\n")

    # more members than threads is ordinary, not an error
    many = Population(tb, [_mh(i, 1.0) for i in 1:(2 * Threads.nthreads() + 3)])
    pass &= check(size(many) == 2 * Threads.nthreads() + 3, "members may outnumber threads\n")

    # the factory builds from the GLOBAL index, in order
    seen = Int[]
    fac = Population(tb, 2) do i
        push!(seen, i)
        (_mh(10 + i, 1.0), Coord(float(i)))
    end
    pass &= check(seen == [1, 2], "factory is called in order with global indices\n")
    pass &= check(systems(fac)[2].x == 2.0, "factory systems stored\n")
    return pass
end

function test_with_parallel_and_on_root()
    pass = true
    tb = ThreadsBackend()
    smps = [_mh(i, 1.0) for i in 1:3]
    syss = [Coord(float(i)) for i in 1:3]
    pop = Population(tb, smps, syss)

    got = zeros(Int, 3)
    with_parallel(pop) do i, sys, sampler
        got[i] = Int(sys.x)
    end
    pass &= check(got == [1, 2, 3], "with_parallel passes (i, system, sampler)\n")

    bare = Population(tb, smps)
    seen = zeros(Int, 3)
    with_parallel(bare) do i, sampler
        seen[i] = i
    end
    pass &= check(seen == [1, 2, 3], "with_parallel passes (i, sampler) without systems\n")

    root = Ref(0)
    on_root(pop) do i, sys, sampler
        root[] = i
    end
    pass &= check(root[] == 1, "on_root runs on the first owned member\n")
    return pass
end

# The collectives have ONE contract on every backend: mutate the destination, return it. The
# old `merge!(values, op, pc)` returned a reduction under Threads and mutated under MPI, so no
# call site was portable — this asserts the single contract instead.
function test_collectives_contract()
    pass = true
    bins = 0.0:1.0:4.0
    smps = [_muca(1, bins), _muca(2, bins)]
    pop = Population(ThreadsBackend(), smps)

    values(MonteCarloX.histogram(logweight(smps[1])))[:] = [1.0, 2.0, 3.0, 4.0]
    values(MonteCarloX.histogram(logweight(smps[2])))[:] = [4.0, 3.0, 2.0, 1.0]

    returned = reduce_to_root!(pop, MonteCarloX.histogram)
    root = values(MonteCarloX.histogram(logweight(smps[1])))
    pass &= check(root == [5.0, 5.0, 5.0, 5.0], "reduce_to_root! mutates the root\n")
    pass &= check(returned === root, "reduce_to_root! returns the destination it mutated\n")
    pass &= check(values(MonteCarloX.histogram(logweight(smps[2]))) == [4.0, 3.0, 2.0, 1.0],
                  "reduce_to_root! leaves non-root members alone\n")

    values(logweight(smps[1]))[:] = [9.0, 9.0, 9.0, 9.0]
    returned = broadcast_from_root!(pop, logweight)
    pass &= check(values(logweight(smps[2])) == [9.0, 9.0, 9.0, 9.0],
                  "broadcast_from_root! copies to every member\n")
    pass &= check(returned === values(logweight(smps[1])), "broadcast_from_root! returns the source\n")

    lw1, lw2 = logweight(smps[1]), logweight(smps[2])
    empty!(MonteCarloX.histogram(lw1))
    empty!(MonteCarloX.histogram(lw2))
    record!(lw2, 2.5)
    reset!(lw2)
    record!(lw1, 0.5)
    merge_statistics!(pop)
    pass &= check(sampled(lw1) == Bool[1, 0, 1, 0],
                  "merge_statistics! unions coverage over members\n")
    pass &= check(sampled(lw2) == Bool[0, 0, 1, 0], "non-root coverage is left alone\n")
    return pass
end

function test_exchange()
    pass = true
    n = 4
    betas = collect(range(0.8, 0.2; length=n))
    smps = [_mh(100 + i, betas[i]) for i in 1:n]
    syss = [Coord(-float(i)) for i in 1:n]
    pop = Population(ThreadsBackend(), smps, syss)

    pass &= check(indices(pop) == collect(1:n), "the permutation starts as the identity\n")
    pass &= check(all(iszero, exchange_statistics(pop).acceptance), "no exchange attempted yet\n")
    for _ in 1:50
        exchange!(pop, s -> s.x)
    end
    pass &= check(sort(indices(pop)) == collect(1:n), "the permutation stays a permutation\n")
    stats = exchange_statistics(pop)
    pass &= check(length(stats.acceptance) == n - 1, "one acceptance rate per adjacent pair\n")
    pass &= check(sum(stats.attempts) > 0, "exchanges were attempted\n")
    pass &= check(all(stats.accepted .<= stats.attempts), "acceptances never exceed attempts\n")

    stats.attempts[1] = -999
    pass &= check(exchange_statistics(pop).attempts[1] != -999, "statistics are copies\n")

    pooled = exchange_statistics(pop; pooled = true)
    stats = exchange_statistics(pop)
    pass &= check(pooled.attempts == stats.attempts && pooled.accepted == stats.accepted,
                  "pooled counts match the local ones on one worker\n")
    pass &= check(pooled.acceptance ==
                  [s > 0 ? a / s : 0.0 for (s, a) in zip(pooled.attempts, pooled.accepted)],
                  "pooled acceptance comes from the pooled counts\n")

    # every member still holds one of the original log-weights, just possibly another rung
    held = sort([coef(logweight(a)) for a in samplers(pop)])
    pass &= check(held == sort([-b for b in betas]), "the log-weights are permuted, not altered\n")

    reset!(pop)
    pass &= check(indices(pop) == collect(1:n) && all(iszero, exchange_statistics(pop).attempts),
                  "reset! restores the identity\n")

    threw = try; exchange!(pop, s -> s.x; move=:nonsense); false; catch e; e isa ArgumentError; end
    pass &= check(threw, "an unknown move is rejected\n")
    return pass
end

# move = :systems is the other convention: systems travel, each member keeps its weight,
# so the ladder permutation must stay the identity.
function test_exchange_systems()
    pass = true
    n = 4
    betas = collect(range(0.8, 0.2; length=n))
    smps = [_mh(200 + i, betas[i]) for i in 1:n]
    syss = [Coord(-float(i)) for i in 1:n]
    pop = Population(ThreadsBackend(), smps, syss)

    for _ in 1:20
        exchange!(pop, s -> s.x; move=:systems)
    end
    pass &= check(indices(pop) == collect(1:n), ":systems leaves the permutation alone\n")
    pass &= check(sort([coef(logweight(a)) for a in samplers(pop)]) == sort([-b for b in betas]),
                  ":systems leaves each member on its own weight\n")
    pass &= check(sort([s.x for s in systems(pop)]) == sort([-float(i) for i in 1:n]),
                  ":systems permutes the systems\n")
    pass &= check(sum(exchange_statistics(pop).attempts) > 0, ":systems still tallies attempts\n")
    return pass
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
    return true
end

# A measurement that belongs to a ladder position rather than to a member: record the index
# alongside the value, gather, then group. Forgetting the gather leaves empty traces rather than
# a plausible wrong average.
function test_trace_grouping()
    pass = true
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
    pass &= check(length(sorted) == n, "one trace per ladder position\n")
    pass &= check(sum(length, sorted) == 10 * n, "every sample lands in exactly one trace\n")

    # grouped traces compose with fit to give the histograms wham consumes
    hists = [fit(BinnedObject, g, 0.0:1.0:3.0)
             for g in sort_samples([([1, 2, 1, 3, 1], [0.5, 1.5, 0.5, 2.5, 9.9])], 3)]
    pass &= check(values(hists[1]) == [2, 0, 0], "labelled samples land in their own bins\n")
    pass &= check(values(hists[2]) == [0, 1, 0] && values(hists[3]) == [0, 0, 1],
                  "every label gets its own histogram\n")
    pass &= check(sum(sum(values(h)) for h in hists) == 4, "out-of-range samples are dropped\n")
    return pass
end

# `combine` folds the per-member results and reduces across workers: a convergence loop that
# broke on one worker's members alone would stop early under MPI.
function test_with_parallel_combine()
    pass = true
    smps = [_mh(i, 0.1 * i) for i in 1:4]
    syss = [Coord(float(i)) for i in 1:4]
    pop = Population(ThreadsBackend(), smps, syss)

    pass &= check(with_parallel((m, sys, sampler) -> sys.x > 0, pop; combine = &),
                  "every member satisfies it\n")
    pass &= check(!with_parallel((m, sys, sampler) -> sys.x > 2, pop; combine = &),
                  "one member fails it\n")
    pass &= check(with_parallel((m, sys, sampler) -> sys.x, pop; combine = +) == 10.0,
                  "combine folds with any operator\n")
    pass &= check(with_parallel((m, sys, sampler) -> sys.x, pop) === nothing,
                  "without combine nothing is collected\n")

    seen = Int[]
    with_parallel(pop; combine = &) do m, sys, sampler
        push!(seen, m); true
    end
    pass &= check(sort(seen) == collect(1:4), "every member is visited\n")
    return pass
end

# One log-density out of members that each learned a slice of the spectrum. The members here are
# handed an exact answer, so the solve must reproduce it to numerical precision.
function test_wham_population()
    pass = true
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
    pass &= check(length(x) == length(spectrum), "the solve spans every window\n")
    truth = lng.(x) .- minimum(lng.(x))
    pass &= check(maximum(abs.(log_g .- truth)) < 1e-8, "gathered windows reproduce the truth\n")
    return pass
end

# `rank` is a method of LinearAlgebra's generic, not a MonteCarloX-owned one, so a worker
# index and a matrix rank coexist under one name and `using MonteCarloX, LinearAlgebra`
# leaves it bound. Dispatch separates them; the types are disjoint.
function test_rank_extends_linearalgebra()
    pass = true
    pass &= check(MonteCarloX.rank === LinearAlgebra.rank, "rank is LinearAlgebra's generic\n")
    pass &= check(rank(ThreadsBackend()) == 0, "a Threads backend is rank 0\n")
    pass &= check(rank([1.0 2.0; 2.0 4.0]) == 1, "matrix rank still dispatches\n")
    return pass
end

function test_collectives_composite()
    pass = true
    bins = 0.0:1.0:3.0
    smps = [MetropolisSampler(MersenneTwister(100 + i),
                              BoltzmannEnsemble(:E; β = 1.0) + MulticanonicalEnsemble(:M2, bins))
            for i in 1:2]
    pop = Population(ThreadsBackend(), smps)

    values(MonteCarloX.histogram(smps[1]))[:] = [1.0, 2.0, 3.0]
    values(MonteCarloX.histogram(smps[2]))[:] = [3.0, 2.0, 1.0]
    merge_statistics!(pop)
    pass &= check(values(MonteCarloX.histogram(smps[1])) == [4.0, 4.0, 4.0],
                  "a composite target pools onto the root\n")
    pass &= check(values(MonteCarloX.histogram(smps[2])) == [3.0, 2.0, 1.0],
                  "a composite target leaves the other member alone\n")

    adaptive = MonteCarloX._adaptive_logweight.(smps)
    values(adaptive[1])[:] = [7.0, 8.0, 9.0]
    distribute_logweight!(pop)
    pass &= check(values(adaptive[2]) == [7.0, 8.0, 9.0],
                  "a composite target gets the refined weights back\n")
    return pass
end

@testset "Populations" begin
    @test test_distribute()
    @test test_population_construction()
    @test test_with_parallel_and_on_root()
    @test test_collectives_contract()
    @test test_collectives_composite()
    @test test_exchange()
    @test test_exchange_systems()
    @test test_exchange_systems_with_composite_logweights()
    @test test_trace_grouping()
    @test test_with_parallel_combine()
    @test test_wham_population()
    @test test_rank_extends_linearalgebra()
end
