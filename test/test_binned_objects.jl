using MonteCarloX
using StatsBase
using Test
import MonteCarloX: DiscreteBinning, ContinuousBinning, ArbitraryContinuousBinning

function test_binned_object_discrete()
    # 1D
    bins = 0:2:10
    bo = BinnedObject(bins)
    @test bo isa BinnedObject{1,Float64,DiscreteBinning{Int64}}
    @test all(iszero, values(bo))
    @test size(bo) == (6,)
    @test bo.bins[1].start == 0
    @test bo.bins[1].step == 2
    @test centers(bo) == [0, 2, 4, 6, 8, 10]
    @test domain(bo) == 0:2:10

    bo[4] = 1.5
    @test bo[4] == 1.5
    @test bo(4) == bo[4]

    # vector domain constructor
    bins_vec = [0, 2, 4, 6, 8, 10]
    bo_vec = BinnedObject(bins_vec, 0.0)
    @test bo_vec isa BinnedObject{1,Float64,DiscreteBinning{Int64}}
    @test all(iszero, values(bo_vec))
    @test size(bo_vec) == (6,)
    @test bo_vec.bins[1].start == 0
    @test bo_vec.bins[1].step == 2
    @test centers(bo_vec) == bins_vec
    @test bin_edges(bo_vec) == -1:2:11

    # single-bin vector throws
    threw = try; BinnedObject([0], 0.0); false; catch err; err isa ArgumentError; end
    @test threw

    # non-equidistant bins throw
    threw = try; BinnedObject([0, 1, 3], 0.0); false; catch err; err isa ArgumentError; end
    @test threw

    # unsupported domain type throws
    threw = try; BinnedObject("invalid domain", 0.0); false; catch err; err isa ArgumentError; end
    @test threw

    # non-integer DiscreteBinning
    bins_float = 0.0:2.0:10.0
    b = DiscreteBinning(first(bins_float), step(bins_float), length(bins_float))
    @test b isa DiscreteBinning{Float64}
    @test centers(b) == collect(bins_float)
    @test bin_edges(b) == collect(-1.0:2.0:11.0)
    @test MonteCarloX._binindex(b, 4.0) == 3

    # _assert_same_domain
    bo2 = BinnedObject(0:2:10, 0.0)
    @test MonteCarloX._assert_same_domain(bo, bo2) == nothing
    bo3 = BinnedObject(0:1:10, 0.0)
    threw = try; MonteCarloX._assert_same_domain(bo, bo3); false; catch err; err isa ArgumentError; end
    @test threw

    # 2D
    bins2d = (0:1:5, 0:2:10)
    bo2d = BinnedObject(bins2d, 0.0)
    @test bo2d isa BinnedObject{2, Float64, DiscreteBinning{Int64}}
    @test all(iszero, values(bo2d))
    @test size(bo2d) == (6, 6)
    @test bo2d.bins[1].start == 0
    @test bo2d.bins[2].start == 0
    @test bo2d.bins[1].step == 1
    @test bo2d.bins[2].step == 2
    @test centers(bo2d) == ([0, 1, 2, 3, 4, 5], [0, 2, 4, 6, 8, 10])
    @test domain(bo2d) == (0:1:5, 0:2:10)
    @test bin_edges(bo2d) == (collect(-0.5:1.0:5.5), collect(-1.0:2.0:11.0))

    bo2d[3, 4] = -0.5
    @test bo2d[3, 4] == -0.5
    @test bo2d(3, 4) == bo2d[3, 4]
end

function test_binned_object_continuous()
    # 1D
    range = 0.0:1.0:4.0
    bo = BinnedObject(range, 0.0)
    @test bo isa BinnedObject{1,Float64,ContinuousBinning{Float64}}
    @test all(iszero, values(bo))
    @test size(bo) == (4,)
    @test bin_edges(bo) == collect(range)
    @test centers(bo) == [0.5, 1.5, 2.5, 3.5]
    @test domain(bo) == 0.5:1.0:3.5

    # continuous interpretation from integer vector
    range_int = 0:1:4
    bo_vec = BinnedObject(collect(range_int), 0.0; interpretation=:continuous)
    @test bo_vec isa BinnedObject{1,Float64,ContinuousBinning{Float64}}
    @test bo_vec == bo

    # explicit discrete mode for float ranges
    bo_discrete_float = BinnedObject(range, 0.0; interpretation=:discrete)
    @test bo_discrete_float isa BinnedObject{1,Float64,DiscreteBinning{Float64}}
    @test centers(bo_discrete_float) == collect(range)
    @test bin_edges(bo_discrete_float) == collect(-0.5:1.0:4.5)

    # indexing by coordinate
    bo[1.2] = 1.5
    @test values(bo)[2] == 1.5
    @test bo[1.2] == 1.5
    @test bo(1.2) == bo[1.2]

    # _assert_same_domain
    bo2 = BinnedObject(range, 0.0)
    @test MonteCarloX._assert_same_domain(bo, bo2) == nothing

    bo3 = BinnedObject(0.0:0.5:4.0, 0.0)
    threw = try; MonteCarloX._assert_same_domain(bo, bo3); false; catch err; err isa ArgumentError; end
    @test threw

    bo_discrete = BinnedObject(0:1:4, 0.0)
    threw = try; MonteCarloX._assert_same_domain(bo, bo_discrete); false; catch err; err isa ArgumentError; end
    @test threw

    # 2D
    range2d = (0.0:1.0:3.0, 0.0:2.0:6.0)
    bo2d = BinnedObject(range2d, 0.0)
    @test bo2d isa BinnedObject{2,Float64,ContinuousBinning{Float64}}
    @test all(iszero, values(bo2d))
    @test size(bo2d) == (3, 3)
    @test bin_edges(bo2d, 1) == collect(range2d[1])
    @test bin_edges(bo2d, 2) == collect(range2d[2])
    @test bin_edges(bo2d) == (collect(range2d[1]), collect(range2d[2]))
    @test centers(bo2d) == ([0.5, 1.5, 2.5], [1.0, 3.0, 5.0])
    @test domain(bo2d) == (0.5:1.0:2.5, 1.0:2.0:5.0)
    @test centers(bo2d, 1) == [0.5, 1.5, 2.5]
    @test centers(bo2d, 2) == [1.0, 3.0, 5.0]

    bo2d[1.2, 2.5] -= 0.5
    @test values(bo2d)[2,2] == -0.5
    @test bo2d[1.2, 2.5] == -0.5
    @test bo2d(1.2, 2.5) == bo2d[1.2, 2.5]

    # vector edges forced to discrete
    bo_vec_discrete = BinnedObject(collect(range), 0.0; interpretation=:discrete)
    @test bo_vec_discrete isa BinnedObject{1,Float64,DiscreteBinning{Float64}}
    @test centers(bo_vec_discrete) == collect(range)

    # invalid interpretation throws
    threw = try; BinnedObject(range, 0.0; interpretation=:not_a_mode); false; catch err; err isa ArgumentError; end
    @test threw
end

function test_binned_object_arbitrary_continuous()
    # ArbitraryContinuousBinning from non-uniform vector
    grid = [0.0, 1.0, 3.0, 6.0, 10.0]
    bo = BinnedObject(grid, 0.0; interpretation=:continuous)
    @test bo isa BinnedObject{1,Float64,ArbitraryContinuousBinning{Float64}}
    @test size(bo) == (4,)
    @test bin_edges(bo) == grid
    @test centers(bo) == [0.5, 2.0, 4.5, 8.0]

    # indexing
    bo[0.5] = 2.0
    @test values(bo)[1] == 2.0
    bo[5.0] = 3.0
    @test values(bo)[3] == 3.0
    @test bo(5.0) == 3.0

    # promotion from ContinuousBinning
    uniform = ContinuousBinning(0.0, 1.0, 4)
    arb = ArbitraryContinuousBinning(uniform)
    @test arb isa ArbitraryContinuousBinning{Float64}
    @test bin_edges(arb) == bin_edges(uniform)
    @test centers(arb) == centers(uniform)
end

function test_binned_object_boundary()
    # ── ErrorBoundary (default) ──
    bo_err = BinnedObject(0:4, 1.0)
    threw = try; bo_err(-1); false; catch; true; end
    @test threw
    threw = try; bo_err[-1] = 5.0; false; catch; true; end
    @test threw

    # ── NegInfBoundary ──
    bo_lw = BinnedObject(0:4, 1.0; boundary=NegInfBoundary())
    @test bo_lw(-1) == -Inf
    @test bo_lw(5) == -Inf
    @test bo_lw(2) == 1.0
    # setindex! is no-op for OOB
    bo_lw[-1] = 99.0
    @test all(values(bo_lw) .== 1.0)

    # ── ZeroBoundary ──
    bo_hist = BinnedObject(0:4, 1.0; boundary=ZeroBoundary())
    @test bo_hist(-1) == 0.0
    @test bo_hist(5) == 0.0
    @test bo_hist(2) == 1.0
    # setindex! is no-op for OOB
    bo_hist[-1] = 99.0
    @test all(values(bo_hist) .== 1.0)
    # += pattern safe for OOB
    bo_hist[-1] += 1
    @test all(values(bo_hist) .== 1.0)

    # ── Boundary preserved by zero() ──
    z = zero(bo_lw)
    @test z(-1) == -Inf

    # ── Continuous with boundary ──
    bo_cont = BinnedObject(0.0:1.0:4.0, 0.0; boundary=NegInfBoundary())
    @test bo_cont(-0.5) == -Inf
    @test bo_cont(4.5) == -Inf
    @test bo_cont(0.5) == 0.0

    # ── 2D with boundary ──
    bo2d = BinnedObject((0:2, 0:2), 1.0; boundary=ZeroBoundary())
    @test bo2d(-1, 1) == 0.0
    @test bo2d(1, -1) == 0.0
    @test bo2d(1, 1) == 1.0
end

function test_binned_object_interpolation()
    # Source: coarse grid with known linear values  f(x) = 2x
    source = BinnedObject(0:2:10, 0.0)
    for (i, x) in enumerate(centers(source))
        values(source)[i] = 2.0 * x
    end

    # Target: finer grid, same domain
    target = BinnedObject(0:1:10, 0.0)
    MonteCarloX.set_values!(target, source)
    for (i, x) in enumerate(centers(target))
        @test values(target)[i] ≈ 2.0 * x
    end

    # Target extends beyond source domain — constant extrapolation
    target_wide = BinnedObject(-2:1:12, 0.0)
    MonteCarloX.set_values!(target_wide, source)
    @test values(target_wide)[1] ≈ values(source)[1]
    @test values(target_wide)[end] ≈ values(source)[end]

    # Continuous binning
    source_cont = BinnedObject(0.0:1.0:4.0, 0.0)  # edges, 4 bins with centers 0.5,1.5,2.5,3.5
    src_cs = centers(source_cont)
    for (i, x) in enumerate(src_cs)
        values(source_cont)[i] = x^2
    end
    target_cont = BinnedObject(0.0:0.5:4.0, 0.0)  # finer edges, centers 0.25,0.75,1.25,...
    MonteCarloX.set_values!(target_cont, source_cont)
    # target center 0.75 is quarter-way between src centers 0.5 and 1.5
    # src values: 0.25 (at 0.5), 2.25 (at 1.5)
    # t = (0.75 - 0.5) / (1.5 - 0.5) = 0.25, expect 0.75*0.25 + 0.25*2.25 = 0.75
    tgt_cs = centers(target_cont)
    idx = findfirst(x -> x ≈ 0.75, tgt_cs)
    @test values(target_cont)[idx] ≈ 0.75

    # rescale_bins: source in absolute coords, target in rescaled coords
    # source bins at E = 0,10,20 with values 0,1,2; rescale_bins=2 maps to 0,20,40
    source_abs = BinnedObject(0:10:20, 0.0)
    values(source_abs) .= [0.0, 1.0, 2.0]
    target_rescaled = BinnedObject(0:5:40, 0.0)
    MonteCarloX.set_values!(target_rescaled, source_abs; rescale_bins=2)
    # target center 10 maps to source x=10/2=5, midpoint of src 0 and 10 → 0.5
    @test target_rescaled[10] ≈ 0.5
    # target center 20 maps to source x=20/2=10 → 1.0
    @test target_rescaled[20] ≈ 1.0

    # rescale_values
    MonteCarloX.set_values!(target_rescaled, source_abs; rescale_bins=2, rescale_values=3.0)
    @test target_rescaled[20] ≈ 3.0

    # Source with too few bins throws
    source_tiny = BinnedObject(0:0, 0.0)
    threw = try; MonteCarloX.set_values!(target, source_tiny); false; catch err; err isa ArgumentError; end
    @test threw
end

function test_binned_object_push_empty()
    h = BinnedObject(-4:2:4, 0.0; boundary=ZeroBoundary())
    @test all(iszero, values(h))
    @test h isa BinnedObject{1,Float64,DiscreteBinning{Int},ZeroBoundary}

    push!(h, 0)
    push!(h, 0)
    push!(h, 2)
    @test h[0] == 2.0
    @test h[2] == 1.0
    @test h[-2] == 0.0

    # out of bounds push! on ZeroBoundary is a no-op
    push!(h, 100)
    push!(h, -100)
    @test sum(values(h)) == 3.0

    # 2D push!
    h2d = BinnedObject((0:2, 0:2), 0.0; boundary=ZeroBoundary())
    push!(h2d, (1, 2))
    push!(h2d, (1, 2))
    @test h2d[1, 2] == 2.0
    @test sum(values(h2d)) == 2.0

    # empty!
    empty!(h)
    @test all(iszero, values(h))
    empty!(h2d)
    @test all(iszero, values(h2d))
end

function test_edges_statsbase_histogram()
    # Same convention as the BinnedObject methods: 1D returns the edge vector itself,
    # N-D an N-tuple, and a dim argument selects one axis.
    h = fit(Histogram, [0.1, 0.4, 0.9], 0.0:0.25:1.0)
    @test bin_edges(h) == h.edges[1]
    @test bin_edges(h) isa AbstractVector
    @test bin_edges(h, 1) == h.edges[1]

    h2 = fit(Histogram, ([0.1, 0.4], [1.0, 3.0]), (0.0:0.5:1.0, 0.0:1.0:4.0))
    @test bin_edges(h2) == h2.edges
    @test bin_edges(h2) isa Tuple
    @test bin_edges(h2, 2) == h2.edges[2]

    # A BinnedObject and a Histogram over the same grid agree, so the accessor is uniform
    # across both even though their edge containers differ (Vector vs range).
    bo = BinnedObject(0.0:0.25:1.0; interpretation=:continuous)
    @test collect(bin_edges(bo)) == collect(bin_edges(h))
end

@testset "BinnedObject" begin
    @testset "Discrete" begin
        test_binned_object_discrete()
    end
    @testset "Continuous" begin
        test_binned_object_continuous()
    end
    @testset "ArbitraryContinuous" begin
        test_binned_object_arbitrary_continuous()
    end
    @testset "Boundary" begin
        test_binned_object_boundary()
    end
    @testset "Interpolation" begin
        test_binned_object_interpolation()
    end
    @testset "Push & Empty" begin
        test_binned_object_push_empty()
    end
    @testset "StatsBase.Histogram edges" begin
        test_edges_statsbase_histogram()
    end
    @testset "mergewith! & similar" begin
        a, b = BinnedObject(0:3, 0.0), BinnedObject(0:3, 0.0)
        values(a) .= [1.0, 2.0, 3.0, 4.0]
        values(b) .= [4.0, 3.0, 2.0, 1.0]
        @test mergewith!(+, a, b) === a
        @test values(a) == [5.0, 5.0, 5.0, 5.0]
        @test values(b) == [4.0, 3.0, 2.0, 1.0]
        @test values(mergewith!(+, BinnedObject(0:3, 0.0), a, b)) == [9.0, 8.0, 7.0, 6.0]
        @test_throws ArgumentError mergewith!(+, a, BinnedObject(0:4, 0.0))

        m = similar(a, Bool)
        @test m isa BinnedObject{1,Bool}
        @test centers(m) == centers(a)
        @test !any(values(m))
        values(m) .= [true, false, true, false]
        @test values(mergewith!(|, m, similar(a, Bool))) == [true, false, true, false]
    end
    @testset "fit from samples" begin
        h = fit(BinnedObject, [0.5, 0.5, 2.5, 9.9], 0:3)
        @test h isa BinnedObject{1,Int}
        @test values(h) == [2, 0, 1, 0]
        @test centers(h) == collect(0:3)
        @test values(fit(BinnedObject, Float64[], 0:3)) == [0, 0, 0, 0]
    end
end
