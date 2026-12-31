@testset "Spin types" begin
    @test states(Spin(1//2)) == (Int8(-1), Int8(1))
    @test states(Spin(1)) == (Int8(-1), Int8(0), Int8(1))
    @test states(Spin(3//2)) == (Int8(-3), Int8(-1), Int8(1), Int8(3))
    @test states(Spin(2)) == (Int8(-2), Int8(-1), Int8(0), Int8(1), Int8(2))
    for bad in (1//3, 0.7, 0, -1)
        @test_throws ArgumentError Spin(bad)
    end

    rng = MersenneTwister(17)
    for S in (1//2, 1, 3//2)
        spintype = Spin(S)
        for s_old in states(spintype)
            draws = [propose_state(rng, spintype, s_old) for _ in 1:300]
            @test Set(draws) == Set(s for s in states(spintype) if s != s_old)
        end
    end
    alloc_probe(r, st, s) = @allocated propose_state(r, st, s)
    alloc_probe(rng, Spin(3//2), Int8(1))
    @test alloc_probe(rng, Spin(3//2), Int8(1)) == 0

    s_xy = propose_state(rng, XYSpin(), cis(0.3), 0.5)
    @test abs(abs(s_xy) - 1) < 1e-12
    @test abs(angle(s_xy) - 0.3) <= 0.5 + 1e-12
    @test all(abs(sum(abs2, rand(rng, HeisenbergSpin())) - 1) < 1e-12 for _ in 1:100)
end

@testset "Lattice partner tables vs Graphs.grid" begin
    for dims in ((5,), (4, 5), (3, 4, 5), (3, 3, 3, 3))
        nbrs = MCXSpins.lattice_partners(dims)
        g = Graphs.SimpleGraphs.grid(collect(dims); periodic=true)
        @test length(nbrs) == Graphs.nv(g)
        @test all(i -> sort(collect(nbrs[i])) == sort(Graphs.neighbors(g, i)), eachindex(nbrs))
    end

    # L = 2: + and − neighbor coincide and the PBC convention counts the bond twice
    @test count(==(2), MCXSpins.lattice_partners((2, 3))[1]) == 2

    for dims in ((4, 5), (3, 4, 5))
        pos, neg = MCXSpins.oriented_partners(dims)
        nbrs = MCXSpins.lattice_partners(dims)
        D, N = length(dims), prod(dims)
        @test all(pos[neg[i][d]][d] == i && neg[pos[i][d]][d] == i for i in 1:N, d in 1:D)
        @test all(sort([pos[i]..., neg[i]...]) == sort(collect(nbrs[i])) for i in 1:N)
    end
end

@testset "Finite differences across term combinations" begin
    L = 8
    rng = MersenneTwister(2026)
    hvec = randn(MersenneTwister(55), L * L)                 # site-dependent (random) field
    g = Graphs.SimpleGraphs.grid([L, L]; periodic=false)     # open boundaries: degree varies
    Js = test_lattice_J([L, L], MersenneTwister(31))

    for sys in (IsingSystem([L, L]; J=1.3, h=0.4),
                IsingSystem([L, L]; J=1.3, h=hvec),
                BlumeCapelSystem([L, L]; J=1.1, D=0.7, h=0.3),
                IsingSystem(g; J=1.3, h=0.4),
                BlumeCapelSystem(g; J=1.1, D=0.7, h=0.3),
                IsingSystem(Js; h=0.4),
                BlumeCapelSystem(Js; D=0.7, h=0.3))
        init!(sys, :random, rng=rng)
        @test finite_diff_dev(sys, MersenneTwister(7), 100) < 1e-10
    end
end

@testset "Caches, spin types and shape checks" begin
    rng = MersenneTwister(11)

    sys = IsingSystem([8, 8]; J=1.3, h=0.4)
    init!(sys, :random, rng=rng)
    run_flips!(sys, GlauberSampler(MersenneTwister(1), BoltzmannEnsemble(β=0.5)), 5000)
    @test cache_drift(sys) == 0                    # Int caches: exactly zero drift

    s32 = SpinSystem(Spin(3//2), (PairInteraction(1, MCXSpins._init_partners([8, 8])),
                                  CrystalField(0.3)), 64)
    init!(s32, :random, rng=rng)
    @test finite_diff_dev(s32, MersenneTwister(2), 100) < 1e-10

    xysys = XYSystem([8, 8]; J=1.0)
    @test energy(xysys) ≈ -2.0 * 64                # aligned: E = −J·(#bonds) = −2JN
    init!(xysys, :random, rng=rng)
    @test finite_diff_dev(xysys, MersenneTwister(3), 100, 0.7) < 1e-9

    hsys = HeisenbergSystem([4, 4, 4]; J=1.0)
    @test energy(hsys) ≈ -3.0 * 64
    init!(hsys, :random, rng=rng)
    @test finite_diff_dev(hsys, MersenneTwister(4), 100) < 1e-9

    # An SVector is ONE element of spin space: the uniform kind, which takes over :M.
    pair16() = PairInteraction(1.0, MCXSpins._init_partners([4, 4]), Ref(0.0))
    hfield = SpinSystem(HeisenbergSpin(), (pair16(), ExternalField(SVector(0.0, 0.0, 0.5))), 16)
    @test keys(hfield.interactions) == (:E_pair, :M)
    @test energy(hfield) ≈ -2.0 * 16 - 0.5 * 16
    init!(hfield, :random, rng=rng)
    @test finite_diff_dev(hfield, MersenneTwister(14), 100) < 1e-9
    @test cache_drift(hfield) < 1e-12

    hpersite = ExternalField(fill(SVector(0.0, 0.0, 0.5), 16))
    @test MCXSpins.observable(hpersite) == :E_field
    @test SpinSystem(HeisenbergSpin(), (pair16(), hpersite), 16) isa SpinSystem

    @test_throws ArgumentError SpinSystem(HeisenbergSpin(),      # 9 field entries, 16 sites
                                          (pair16(), ExternalField(fill(SVector(0.0, 0.0, 0.5), 9))), 16)
    @test_throws ArgumentError SpinSystem(Spin(1//2),            # spin-space mismatch
                                          (PairInteraction(1, MCXSpins._init_partners([4, 4])),
                                           ExternalField(SVector(0.0, 0.0, 0.5))), 16)

    hop = HopfieldSystem(rand(MersenneTwister(12), Int8[-1, 1], 60, 3))
    init!(hop, :random, rng=rng)
    @test finite_diff_dev(hop, MersenneTwister(5), 100) < 1e-9

    ea = EdwardsAndersonSystem([8, 8]; rng=MersenneTwister(3))
    init!(ea, :random, rng=rng)
    run_flips!(ea, GlauberSampler(MersenneTwister(6), BoltzmannEnsemble(β=1.0)), 5000)
    @test cache_drift(ea) < 1e-9
end

@testset "init!, observables and geometry queries" begin
    bc = BlumeCapelSystem([6, 6]; J=1.1, D=0.7, h=0.3)
    init!(bc, :down)
    @test magnetization(bc) == -36
    init!(bc, :zero)
    @test magnetization(bc) == 0
    init!(bc, :up)
    @test magnetization(bc) == 36 == magnetization(bc; full=true)
    @test energy(bc) ≈ energy(bc; full=true)
    @test_throws ErrorException init!(bc, :sideways)
    @test_throws ErrorException init!(bc, :random)                  # :random requires an rng
    @test_throws ErrorException init!(IsingSystem([4, 4]), :zero)   # no σ = 0 state

    @test magnetization(XYSystem([4, 4])) isa ComplexF64
    @test magnetization(HeisenbergSystem([4, 4])) isa SVector{3,Float64}

    nbrs = MCXSpins.lattice_partners((4, 4))
    sys = IsingSystem([4, 4]; J=1.0, h=0.2)
    @test all(i -> sort(collect(partners(sys.interactions[1], i))) == sort(collect(nbrs[i])), 1:16)
    @test partners(sys.interactions[2], 1) == ()          # on-site term: no partners
    @test geometry(sys) == (4, 4)

    msys = IsingSystem(test_lattice_J([4, 4], MersenneTwister(5)); geometry=(4, 4))
    @test all(i -> sort(collect(partners(msys.interactions[1], i))) == sort(collect(nbrs[i])), 1:16)

    # pair and cone terms both list the lattice neighbors, concatenated without deduplication
    nr = VisionConeIsingSystem([4, 4]; κ=0.3)
    @test all(i -> sort(unique(collect(partners(nr, i)))) == sort(collect(nbrs[i])), 1:16)

    @test geometry(IsingSystem(Graphs.SimpleGraphs.grid([4, 4]; periodic=false))) isa Graphs.SimpleGraph
    @test geometry(IsingSystem(test_lattice_J([4, 4], MersenneTwister(6)))) === nothing
end

@testset "Symmetry trait: asymmetric couplings have no Hamiltonian" begin
    rng = MersenneTwister(21)
    nrbc = VisionConeBlumeCapelSystem([8, 8]; κ=0.5, D=0.5)
    @test nrbc.interactions[1] isa PairInteraction
    @test nrbc.interactions[2] isa VisionConeInteraction
    @test nrbc.interactions[3].Δ == 0.5
    init!(nrbc, :random, rng=rng)
    @test !is_hamiltonian(nrbc)
    @test_throws ErrorException energy(nrbc)
    @test MCXSpins.symmetry(nrbc.interactions.E_pair) isa MCXSpins.SymmetricCoupling
    @test !(MCXSpins.symmetry(nrbc.interactions.E_cone) isa MCXSpins.SymmetricCoupling)
    @test symmetric_energy(nrbc) ≈ energy(nrbc.interactions.E_pair) + energy(nrbc.interactions.M2)
    run_flips!(nrbc, GlauberSampler(MersenneTwister(7), BoltzmannEnsemble(β=0.6)), 5000)
    @test cache_drift(nrbc) == 0
    @test magnetization(nrbc) == sum(Int, nrbc.spins)
    @test nrbc.interactions.M2.cache[] == sum(s -> Int(s)^2, nrbc.spins)

    # Directed J_ij: the dynamics runs, energy refuses.
    dir = IsingSystem(test_lattice_J([8, 8], MersenneTwister(41); directed=true))
    init!(dir, :random, rng=rng)
    sampler = GlauberSampler(MersenneTwister(8), BoltzmannEnsemble(β=0.5))
    run_flips!(dir, sampler, 3000)
    @test 0 < acceptance_rate(sampler) < 1
    @test !is_hamiltonian(dir)
    @test_throws ErrorException energy(dir)
end

@testset "Vision cone: kappa=0 reduces to equilibrium, kappa>0 is asymmetric" begin
    # At κ = 0 the cone term vanishes, so ΔE and the whole shared-seed trajectory must match.
    rng = MersenneTwister(2026)
    for (nr, eq, seed) in ((VisionConeIsingSystem([6, 6]; κ=0.0, J=1), IsingSystem([6, 6]; J=1), 5),
                           (VisionConeBlumeCapelSystem([6, 6]; κ=0.0, D=0.75, J=1),
                            BlumeCapelSystem([6, 6]; J=1, D=0.75), 6))
        init!(nr, :random, rng=rng)
        init!(eq, nr.spins)
        dE(s, i) = delta_observable(s, Val(:E), i, Int8(-s.spins[i]))
        @test maximum(abs(dE(nr, i) - dE(eq, i)) for i in 1:36) == 0

        s_nr = GlauberSampler(MersenneTwister(seed), BoltzmannEnsemble(β=0.5))
        s_eq = GlauberSampler(MersenneTwister(seed), BoltzmannEnsemble(β=0.5))
        run_flips!(nr, s_nr, 50 * 36)
        run_flips!(eq, s_eq, 50 * 36)
        @test nr.spins == eq.spins
        @test acceptance_rate(s_nr) == acceptance_rate(s_eq)
        @test symmetric_energy(nr) ≈ energy(eq)
    end

    # 4×4 lattice, site 1: +axis partners (right, up) = (2, 5); −axis = (4, 13). The cone term
    # is ΔE = −(s_new − s_old)·κ·fwd with fwd following the CURRENT spin's cone.
    spins = zeros(Int8, 16)
    spins[2] = -1; spins[5] = -1               # +dir sum = −2
    spins[4] = 1; spins[13] = 1                # −dir sum = +2
    vc = VisionConeIsingSystem([4, 4]; κ=0.5, J=1).interactions[2]
    spins[1] = Int8(1)
    @test MCXSpins.delta(vc, spins, 1, Int8(-1)) == -(-2) * (0.5 * -2) == -2.0
    spins[1] = Int8(-1)
    @test MCXSpins.delta(vc, spins, 1, Int8(1)) == -(2) * (0.5 * 2) == -2.0

    vc0 = VisionConeIsingSystem([4, 4]; κ=0.0, J=1).interactions[2]
    spins[1] = Int8(1)
    @test MCXSpins.delta(vc0, spins, 1, Int8(-1)) == 0.0
end
