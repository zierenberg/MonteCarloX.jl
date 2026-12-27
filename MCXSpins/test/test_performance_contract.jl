# The hot path's speed rests on structural facts, not luck: every per-step container is a
# Tuple or NamedTuple whose keys live in the type, so the folds unroll and nothing allocates;
# and an integer-J Ising keeps its whole ΔE chain in Int, which is what makes tabulated
# acceptance possible. Both have been broken by one-line changes that passed every other test.

# `@allocated` reports the second call, after compilation.
function allocs(f, args...)
    f(args...)
    f(args...)
    return @allocated f(args...)
end

@testset "spin_flip! allocates nothing" begin
    rng() = Xoshiro(20261227)
    boltz = BoltzmannEnsemble(β=0.4)
    for (name, sys, sampler) in (
            ("ising",            IsingSystem([16, 16]),                   MetropolisSampler(rng(), boltz)),
            ("ising glauber",    IsingSystem([16, 16]),                   GlauberSampler(rng(), boltz)),
            ("ising + field",    IsingSystem([16, 16]; h=0.3),            MetropolisSampler(rng(), boltz)),
            ("ising sparse J",   EdwardsAndersonSystem([8, 8]; rng=rng()), MetropolisSampler(rng(), boltz)),
            ("blume-capel",      BlumeCapelSystem([16, 16]; J=1, D=0.5),  MetropolisSampler(rng(), boltz)),
            ("heisenberg",       HeisenbergSystem([8, 8, 8]),             MetropolisSampler(rng(), boltz)),
            ("vision cone",      VisionConeIsingSystem([16, 16]; κ=0.4),  GlauberSampler(rng(), boltz)),
            ("nonlinear target", IsingSystem([16, 16]),
                                 MetropolisSampler(rng(), FunctionLogWeight(x -> -0.4x - 1e-6x^2))),
            ("heat bath",        IsingSystem([16, 16]),                   HeatBathSampler(rng(), boltz)),
            ("heat bath 3state", BlumeCapelSystem([16, 16]; J=1, D=0.5),  HeatBathSampler(rng(), boltz)))
        init!(sys, :random, rng=rng())
        n = allocs(spin_flip!, sys, sampler)
        @test n == 0
        n == 0 || @info "spin_flip! allocated" name n
    end

    xy = XYSystem([16, 16]); init!(xy, :random, rng=rng())
    xy_sampler = MetropolisSampler(rng(), boltz)
    flip_xy!(s, a) = spin_flip!(s, a; Δθ=0.7)
    @test allocs(flip_xy!, xy, xy_sampler) == 0

    kw = IsingSystem([16, 16]); init!(kw, :random, rng=rng())
    @test allocs(spin_exchange!, kw, MetropolisSampler(rng(), boltz)) == 0

    @test allocs(propose_state, rng(), Spin(3//2), Int8(1)) == 0
    @test allocs(energy, IsingSystem([16, 16])) == 0
    @test allocs(magnetization, IsingSystem([16, 16])) == 0
end

@testset "a plain system carries only the terms it was given" begin
    @test keys(IsingSystem([8, 8]).interactions) == (:E_pair,)
    @test keys(IsingSystem([8, 8]; h=0.3).interactions) == (:E_pair, :M)
    @test keys(BlumeCapelSystem([8, 8]; J=1, D=0.5).interactions) == (:E_pair, :M2)
    @test keys(IsingSystem([8, 8]; track_magnetization=true).interactions) == (:E_pair, :M)
    @test magnetization(IsingSystem([8, 8])) == 64            # O(N) fallback, no :M term

    bc = BlumeCapelSystem([8, 8]; J=1, D=0.5)
    @test observable_value(bc, :M2) == 64                     # no reaching into .cache[]
    @test repr(IsingSystem([4, 4])) == "SpinSystem(Spin{1//2}(), (:E_pair,), 16; geometry=(4, 4))"
end

@testset "hot-path containers keep their keys in the type" begin
    sys = IsingSystem([8, 8]; h=0.3)
    δs = MCXSpins.delta_interactions(sys, 1, Int8(-1))
    @test δs isa NamedTuple
    @test isconcretetype(typeof(sys.interactions))
    @test isconcretetype(typeof(δs))

    lw = BoltzmannEnsemble(β=0.4)
    @test MCXSpins.move_coordinates(lw, sys, δs) isa NamedTuple{(:E,)}
end

@testset "integer J keeps the Ising energy chain exact" begin
    sys = IsingSystem([8, 8])
    δs = MCXSpins.delta_interactions(sys, 1, Int8(-1))
    @test MCXSpins.coordinate_delta(sys, δs, Val(:E)) isa Int
    @test energy(sys) isa Int
    @test all(t -> MCXSpins.energy(t) isa Int, values(sys.interactions))
end
