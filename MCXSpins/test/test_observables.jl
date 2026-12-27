# Independent reference: explicit coordinates, cross-checking the stride-based decoding.
function reference_structure_factor(spins, dims, d)
    k = 2π / dims[d]
    lin = LinearIndices(dims)
    z = sum(Int(spins[lin[I]]) * cis(k * (I[d] - 1)) for I in CartesianIndices(dims))
    return abs2(z)
end

@testset "structure_factor" begin
    rng = MersenneTwister(42)
    for sys in (IsingSystem([4, 6]), IsingSystem([3, 4, 5]),
                BlumeCapelSystem([6, 4]; J=1, D=0.5))
        init!(sys, :random, rng=rng)
        for d in eachindex(geometry(sys))
            ref = reference_structure_factor(sys.spins, geometry(sys), d)
            @test isapprox(structure_factor(sys, d), ref; atol=1e-8, rtol=1e-10)
        end
    end

    # |σ e^{ikr}|² = 1 for a single unit spin, independent of its position and the axis.
    one_spin = BlumeCapelSystem([4, 6]; J=1, D=0.0)
    for site in (1, 7, 24)
        init!(one_spin, :zero)
        one_spin.spins[site] = Int8(1)
        MCXSpins.recompute_all!(one_spin)
        @test structure_factor(one_spin, 1) ≈ 1.0
        @test structure_factor(one_spin, 2) ≈ 1.0
    end

    uniform = IsingSystem([8, 8])
    for scheme in (:up, :down)
        init!(uniform, scheme)
        @test structure_factor(uniform, 1) ≈ 0.0 atol = 1e-20
        @test structure_factor(uniform, 2) ≈ 0.0 atol = 1e-20
    end

    thin = IsingSystem([1, 6])
    init!(thin, :random, rng=MersenneTwister(5))
    @test structure_factor(thin, 1) == 0.0      # no nonzero wavevector along an L = 1 axis
    @test structure_factor(thin, 2) > 0.0

    # a bare coupling matrix carries no dims, so lattice observables refuse it
    @test_throws ErrorException structure_factor(IsingSystem(test_lattice_J([4, 4], rng)), 1)
end

@testset "correlation_length" begin
    rng = MersenneTwister(11)
    for sys in (IsingSystem([4, 6]), IsingSystem([3, 4, 5]))
        init!(sys, :random, rng=rng)
        dims = geometry(sys)
        expected = sum(sqrt(max(float(magnetization(sys))^2 / structure_factor(sys, d) - 1, 0.0))
                       / (2 * sin(π / dims[d])) for d in eachindex(dims)) / length(dims)
        @test correlation_length(sys) ≈ expected
    end

    # One flipped spin in an ordered state: S(k) = 4 per axis and S(0) = (N−2)², giving ξ exactly.
    L = 8
    defect = IsingSystem([L, L])
    init!(defect, :up)
    defect.spins[1] = Int8(-1)
    MCXSpins.recompute_all!(defect)
    @test correlation_length(defect) ≈ sqrt((L^2 - 2)^2 / 4 - 1) / (2 * sin(π / L)) rtol = 1e-12

    uniform = IsingSystem([8, 8])
    for scheme in (:up, :down)
        init!(uniform, scheme)
        @test correlation_length(uniform) == 0.0
    end
    zero_bc = BlumeCapelSystem([8, 8]; J=1, D=0.5)
    init!(zero_bc, :zero)
    @test correlation_length(zero_bc) == 0.0

    # axes with L < 2 are skipped, not averaged in as zero
    thin = IsingSystem([1, 6])
    init!(thin, :random, rng=MersenneTwister(5))
    @test correlation_length(thin) ≈
        sqrt(max(float(magnetization(thin))^2 / structure_factor(thin, 2) - 1, 0.0)) / (2 * sin(π / 6))
end

@testset "Fourier observables are flip- and translation-invariant" begin
    sys = IsingSystem([4, 6])
    init!(sys, :random, rng=MersenneTwister(7))
    S = [structure_factor(sys, d) for d in 1:2]
    ξ = correlation_length(sys)

    sys.spins .= .-sys.spins
    MCXSpins.recompute_all!(sys)
    @test [structure_factor(sys, d) for d in 1:2] ≈ S
    @test correlation_length(sys) ≈ ξ

    conf = reshape(copy(sys.spins), geometry(sys))
    sys.spins .= vec(circshift(conf, (1, 2)))
    MCXSpins.recompute_all!(sys)
    @test [structure_factor(sys, d) for d in 1:2] ≈ S
    @test correlation_length(sys) ≈ ξ
end

@testset "Polynomial arithmetic" begin
    p(c...) = BigFloat.(collect(c))
    @test MCXSpins._padd(p(1, 2), p(1, 0, 3)) == p(2, 2, 3)          # unequal lengths pad
    @test MCXSpins._psub(p(1, 2), p(1, 0, 3)) == p(0, 2, -3)
    @test MCXSpins._pmul(p(1, 1), p(1, -1)) == p(1, 0, -1)           # (1+x)(1−x) = 1 − x²
    @test MCXSpins._ppow(p(1, 1), 3) == p(1, 3, 3, 1)                # (1+x)³
    @test MCXSpins._ppow(p(1, 1), 0) == p(1)
    @test MCXSpins._pshift(p(1, 2), 2) == p(0, 0, 1, 2)              # multiply by x²
end

@testset "Exact 2D Ising density of states" begin
    # Independent cross-check: brute-force enumeration of all 2^(L²) configurations.
    function brute_dos(L)
        nbrs = MCXSpins.lattice_partners((L, L))
        N = L^2
        counts = Dict{Int,Int}()
        for c in 0:(2^N - 1)
            E = 0
            for i in 1:N, j in nbrs[i]
                j > i || continue
                E -= (((c >> (i - 1)) & 1) == 1 ? 1 : -1) * (((c >> (j - 1)) & 1) == 1 ? 1 : -1)
            end
            counts[E] = get(counts, E, 0) + 1
        end
        return counts
    end
    g4 = MCXSpins._beale_gk(4)
    @test Dict(4k - 32 => Int(g4[k + 1]) for k in 0:16 if g4[k + 1] > 0) == brute_dos(4)

    for L in (4, 8)
        g = MCXSpins._beale_gk(L)
        @test sum(g) == big(2)^(L^2)
        @test g == reverse(g)                                   # g_k = g_{L²−k}, Eq. (4)
    end
    N = 64                                                      # low-energy series, Eq. (3)
    @test MCXSpins._beale_gk(8)[1:6] == BigInt[2, 0, 2N, 4N, N^2 + 9N, 4N^2 + 24N]

    @test_throws ArgumentError MCXSpins._beale_gk(9)            # Eqs. (12) require even L
end

@testset "Tabulated logDOS: load, or compute and load" begin
    @test_throws ErrorException logdos_exact_ising2D(10)        # no table, compute not asked

    mktempdir() do dir
        @test_throws ErrorException logdos_exact_ising2D(8; dir=dir)
        @test logdos_exact_ising2D(8; dir=dir, compute=true, format=:vector) ==
              logdos_exact_ising2D(8; format=:vector)           # recomputed == shipped table
        @test isfile(MCXSpins._logdos_path_ising2D(8; dir=dir))
        @test logdos_exact_ising2D(8; dir=dir) isa BinnedObject  # the table is there now

        # a rejected L must not leave a partial table behind
        @test_throws ArgumentError logdos_exact_ising2D(9; dir=dir, compute=true)
        @test !isfile(MCXSpins._logdos_path_ising2D(9; dir=dir))
    end
end

@testset "logdos_exact_ising2D formats" begin
    binned = logdos_exact_ising2D(8)
    @test binned isa BinnedObject
    @test binned[-128] == log(2)
    @test binned[0] ≈ 42.41274640460084
    @test isnan(binned[-124])                                  # energy not accessible at L = 8

    vec8 = logdos_exact_ising2D(8; format=:vector)
    @test vec8 isa Vector{Tuple{Int,Float64}}
    @test first(vec8) == (-128, log(2))
    @test last(vec8) == (128, log(2))
    @test logdos_exact_ising2D(8; format=:dict)[0] ≈ 42.41274640460084
    @test_throws ArgumentError logdos_exact_ising2D(8; format=:unknown)
end
