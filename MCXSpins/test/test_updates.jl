@testset "spin_flip! bookkeeping (Metropolis and Glauber)" begin
    for make in (rng -> MetropolisSampler(rng, BoltzmannEnsemble(β=0.4)),
                 rng -> GlauberSampler(rng, BoltzmannEnsemble(β=0.4)))
        sys = BlumeCapelSystem([8, 8]; J=1, D=0.5, h=0.3)
        init!(sys, :random, rng=MersenneTwister(11))
        sampler = make(MersenneTwister(12))
        run_flips!(sys, sampler, 20 * 64)
        @test sampler.steps == 20 * 64
        @test 0 < acceptance_rate(sampler) < 1
        @test all(s in Int8[-1, 0, 1] for s in sys.spins)
        @test magnetization(sys) == sum(Int, sys.spins)
        @test cache_drift(sys) == 0
    end
end

@testset "Heat bath (generic states enumeration)" begin
    βh = 0.5
    hsys = IsingSystem([4, 4])
    init!(hsys, :random, rng=MersenneTwister(51))
    hb = HeatBathSampler(MersenneTwister(52), BoltzmannEnsemble(β=βh))
    run_flips!(hsys, hb, 30_000)
    nh = 150_000
    eh = 0.0
    for _ in 1:nh
        spin_flip!(hsys, hb)
        eh += energy(hsys)
    end
    @test abs(eh / nh / 16 - exact_ising_avg_e(4, βh)) < 0.02

    # The conditional itself: log-weights of every state, the current one's entry at zero.
    for sys in (IsingSystem([4, 4]), BlumeCapelSystem([4, 4]; J=1, D=0.5))
        init!(sys, :random; rng=MersenneTwister(31))
        conditional = HeatBathConditional(BoltzmannEnsemble(β=0.5))
        candidates = states(sys.spintype)
        for value in candidates
            modify!(sys, 1, value)
            @test sys.spins[1] == value
            @test Set(local_alternatives(sys, 1)) == setdiff(Set(candidates), Set((value,)))
            @test delta_observable(sys, Val(:E), 1, value) == 0
            ws = conditional(sys, 1)
            @test ws == map(s -> -0.5 * delta_observable(sys, Val(:E), 1, s), candidates)
            @test ws[findfirst(==(value), candidates)] == 0
        end

        sampler = GibbsSampler(MersenneTwister(32), conditional)
        run_flips!(sys, sampler, 10_000)
        @test steps(sampler) == 10_000
        @test energy(sys) ≈ energy(sys; full=true)
        @test magnetization(sys) == sum(sys.spins)

        # a conditional putting all weight on the current state must never move a spin
        frozen = GibbsSampler(MersenneTwister(33),
            (s, i) -> map(v -> v == s.spins[i] ? 0.0 : -Inf, states(s.spintype)))
        before = copy(sys.spins)
        run_flips!(sys, frozen, 100)
        @test sys.spins == before
        @test energy(sys) ≈ energy(sys; full=true)
    end
end

@testset "Cluster updates" begin
    # ⟨E⟩ of the 8×8 Ising at βc from the exact density of states.
    function exact_mean_energy(β)
        data = logdos_exact_ising2D(8; format=:vector)
        E = Float64.(first.(data))
        lw = last.(data) .- β .* E
        w = exp.(lw .- maximum(lw))
        return sum(E .* w) / sum(w) / 64
    end
    function cluster_mean_energy(scheme, seed, nwarm, nmeas)
        sys = IsingSystem([8, 8])
        init!(sys, :random, rng=MersenneTwister(seed))
        sampler = MetropolisSampler(MersenneTwister(seed + 1), BoltzmannEnsemble(β=1 / 2.269))
        for _ in 1:nwarm; cluster_update!(sys, sampler, scheme); end
        e = 0.0
        for _ in 1:nmeas
            cluster_update!(sys, sampler, scheme)
            e += energy(sys)
        end
        return e / nmeas / 64
    end

    e_exact = exact_mean_energy(1 / 2.269)
    wolff = Wolff()
    @test abs(cluster_mean_energy(wolff, 21, 500, 8_000) - e_exact) < 0.02
    @test 0 < cluster_statistics(wolff).mean_size < 64
    @test cluster_statistics(wolff).moves == 8_500

    sw = SwendsenWang()
    @test abs(cluster_mean_energy(sw, 23, 200, 4_000) - e_exact) < 0.02
    @test cluster_statistics(sw).mean_clusters > 1

    # σ = 0 sites never join a cluster, so pure cluster moves conserve the zero count.
    bc = BlumeCapelSystem([8, 8]; J=1, D=0.5)
    init!(bc, :random, rng=MersenneTwister(28))
    nzeros = count(iszero, bc.spins)
    sampler = MetropolisSampler(MersenneTwister(29), BoltzmannEnsemble(β=0.6))
    for _ in 1:200; cluster_update!(bc, sampler, Wolff()); end
    @test count(iszero, bc.spins) == nzeros

    @test_throws ErrorException cluster_update!(IsingSystem([4, 4]; h=0.3), sampler, Wolff())
    nonlinear = MetropolisSampler(MersenneTwister(1), FunctionLogWeight(x -> -x^2))
    @test_throws ArgumentError cluster_update!(IsingSystem([4, 4]), nonlinear, Wolff())
    @test_throws ArgumentError cluster_update!(IsingSystem([4, 4]), nonlinear, SwendsenWang())

    # One sampler drives both move types, and cluster moves leave the accept counters alone.
    hyb = IsingSystem([8, 8])
    init!(hyb, :random, rng=MersenneTwister(32))
    hyb_sampler = MetropolisSampler(MersenneTwister(31), BoltzmannEnsemble(β=0.5))
    hyb_wolff = Wolff()
    for _ in 1:50
        cluster_update!(hyb, hyb_sampler, hyb_wolff)
        for i in eachindex(hyb.spins); spin_flip!(hyb, hyb_sampler, i); end
    end
    @test cluster_statistics(hyb_wolff).moves == 50
    @test hyb_sampler.steps == 50 * length(hyb.spins)
end

@testset "Kawasaki spin exchange" begin
    for sysk in (IsingSystem([6, 6]; J=1.3, h=randn(MersenneTwister(41), 36)),
                 BlumeCapelSystem([6, 6]; J=1.1, D=0.7, h=0.3),
                 XYSystem([6, 6]; J=1.0))
        init!(sysk, :random, rng=MersenneTwister(42))
        rngk = MersenneTwister(43)
        dev = 0.0
        for _ in 1:100
            i = rand(rngk, 1:36)
            nb = sysk.interactions[1].partners[i]
            j = nb[rand(rngk, 1:length(nb))]
            si, sj = sysk.spins[i], sysk.spins[j]
            δs = MCXSpins.delta(sysk.interactions, sysk.spins, (i, j), (sj, si))
            d = MCXSpins.energy(sysk.interactions, δs)
            E0 = energy(sysk; full=true)
            MCXSpins.commit!(sysk.interactions, δs)
            sysk.spins[i] = sj
            sysk.spins[j] = si
            E1_cached = energy(sysk)
            E1 = energy(sysk; full=true)
            dev = max(dev, abs(E1 - E0 - d), abs(E1_cached - E1))
        end
        @test dev < 1e-10
    end

    # Fixed-Σσ sector equilibrium against exact enumeration (3×3, M = 1).
    βk = 0.7
    ksys = IsingSystem([3, 3])
    init!(ksys, Int8[1, 1, 1, 1, 1, -1, -1, -1, -1])          # Σσ = +1 start
    sampler = MetropolisSampler(MersenneTwister(44), BoltzmannEnsemble(β=βk))
    for _ in 1:20_000; spin_exchange!(ksys, sampler); end
    nk = 200_000
    ek = 0.0
    for _ in 1:nk
        spin_exchange!(ksys, sampler)
        ek += energy(ksys)
    end
    @test abs(ek / nk / 9 - exact_ising_avg_e(3, βk; M=1)) < 0.01
    @test magnetization(ksys) == 1                             # Σσ exactly conserved

    # The cone term defines no two-site delta; the checkerboard makes the swap be attempted.
    nr = VisionConeIsingSystem([4, 4]; κ=0.3)
    init!(nr, Int8[(-1)^(x + y) for y in 1:4 for x in 1:4])
    @test_throws ErrorException spin_exchange!(nr, sampler)
end

@testset "n-fold way on a SpinSystem" begin
    βn = 0.4
    nsys = IsingSystem([4, 4])
    init!(nsys, :random, rng=MersenneTwister(45))
    src = SiteEvents(nsys, NFoldRates(β=βn))
    sampler = KineticSampler(MersenneTwister(46))
    advance!(sampler, src, 500.0; modify! = modify!)
    acc = zeros(2)                                                          # Σ e·Δt, t_prev
    advance!(sampler, src, 40_000.0;
             modify! = modify!,
             observe! = (s, event, t) -> (acc[1] += (t - acc[2]) * energy(nsys);
                                          acc[2] = t; nothing))
    @test abs(acc[1] / acc[2] / 16 - exact_ising_avg_e(4, βn)) < 0.025
    @test sampler.steps > 1000

    # manual step!/modify! loop: caches stay exact through drawn events
    for _ in 1:5_000
        t, event = step!(sampler, src)
        modify!(src, event, t)
    end
    @test energy(nsys) == energy(nsys; full=true)

    @test_throws ErrorException SiteEvents(XYSystem([4, 4]), NFoldRates(β=1.0))  # discrete only
    @test_throws ArgumentError NFoldRates(FunctionLogWeight(x -> -x^2))          # linear only
end

# A non-interacting paramagnet with E = h Σσ has the exact time average ⟨σ⟩ = −tanh(βh).
mutable struct ToyParamagnet
    spins::Vector{Int8}
    h::Float64
end
Base.length(sys::ToyParamagnet) = length(sys.spins)
MCXSpins.local_alternatives(sys::ToyParamagnet, i) = (Int8(-sys.spins[i]),)
MCXSpins.delta_observable(sys::ToyParamagnet, ::Val{:x}, i, s_new) =
    sys.h * (Int(s_new) - Int(sys.spins[i]))
MCXSpins.delta_observable(sys::ToyParamagnet, ::Val{:E}, i, s_new) =
    MCXSpins.delta_observable(sys, Val(:x), i, s_new)
MCXSpins.modify!(sys::ToyParamagnet, i::Int, s_new::Int8) = (sys.spins[i] = s_new; nothing)
MCXSpins.partners(::ToyParamagnet, i) = ()

mutable struct CallbackEventSystem
    value::Int
end

@testset "SiteEvents against a model-owned API" begin
    β, h, N = 0.7, 0.8, 64
    m_exact = -tanh(β * h)

    sys = ToyParamagnet(ones(Int8, N), h)
    src = SiteEvents(sys, NFoldRates(β=β))
    sampler = KineticSampler(MersenneTwister(1))
    advance!(sampler, src, 100.0; modify! = modify!)
    acc = zeros(2)                                                    # Σ m·Δt, t_prev
    advance!(sampler, src, 5_000.0;
             modify! = modify!,
             observe! = (s, event, t) -> (acc[1] += (t - acc[2]) * sum(Int, sys.spins);
                                          acc[2] = t; nothing))
    @test abs(acc[1] / acc[2] / N - m_exact) < 0.02

    # Glauber balance, and the state is untouched between step! and modify!.
    sys2 = ToyParamagnet(ones(Int8, N), h)
    src2 = SiteEvents(sys2, NFoldRates(BoltzmannEnsemble(β=β); balance=GlauberBalance()))
    sampler2 = KineticSampler(MersenneTwister(2))
    m_dt, t_prev, events_ok = 0.0, 0.0, true
    for _ in 1:200_000
        t, event = step!(sampler2, src2)
        m_dt += (t - t_prev) * sum(Int, sys2.spins)
        t_prev = t
        events_ok &= event isa Tuple{Int,Int8}
        modify!(src2, event, t)
    end
    @test events_ok
    @test sampler2.steps == 200_000
    @test abs(m_dt / time(sampler2) / N - m_exact) < 0.05

    # Intrinsic rate rule: a uniform flip rate μ gives the exact Poisson clock 1/(μN).
    μ = 0.5
    sys3 = ToyParamagnet(ones(Int8, N), h)
    src3 = SiteEvents(sys3, (s, i, x) -> μ)
    @test total_rate(src3) ≈ μ * N
    sampler3 = KineticSampler(MersenneTwister(3))
    accm = zeros(2)
    advance!(sampler3, src3, 2_000.0;
             modify! = modify!,
             observe! = (s, event, t) -> (accm[1] += (t - accm[2]) * sum(Int, sys3.spins);
                                          accm[2] = t; nothing))
    @test abs(accm[1] / accm[2] / N) < 0.02
    @test abs(time(sampler3) / sampler3.steps - 1 / (μ * N)) < 0.001

    # Fully callback-driven: no adapter names at all.
    cb = CallbackEventSystem(1)
    src4 = SiteEvents(cb, (s, i, state) -> 1.0;
                      n_sites = 1,
                      alternatives = (s, i) -> (-s.value,),
                      affected = (s, i) -> (),
                      apply! = (s, i, state) -> (s.value = state; nothing))
    sampler4 = KineticSampler(MersenneTwister(3))
    _, event = step!(sampler4, src4)
    modify!(src4, event, time(sampler4))
    @test cb.value == -1
    @test NFoldRates(β=0.2, change=(s, obs, i, state) -> state - s.value)(cb, 1, 1) > 0
end
