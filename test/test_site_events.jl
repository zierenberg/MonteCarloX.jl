# SiteEvents generator: rejection-free sampling (NFoldRates) and intrinsic dynamics through
# the ordinary KMC loop. Reference: a non-interacting paramagnet σᵢ ∈ {−1,+1} with E = h Σσ
# has the exact time-averaged magnetization ⟨σ⟩ = −tanh(βh).

import MonteCarloX: total_rate

mutable struct ToyParamagnet
    spins::Vector{Int8}
    h::Float64
end

MonteCarloX.nsites(sys::ToyParamagnet) = length(sys.spins)
MonteCarloX.local_state(sys::ToyParamagnet, i) = @inbounds sys.spins[i]
MonteCarloX.local_alternatives(sys::ToyParamagnet, i) = (Int8(-sys.spins[i]),)
# the toy serves the unnamed default coordinate :x (and :E, the same thing here)
MonteCarloX.delta_observable(sys::ToyParamagnet, ::Val{:x}, i, s_new) =
    sys.h * (Int(s_new) - Int(sys.spins[i]))
MonteCarloX.delta_observable(sys::ToyParamagnet, ::Val{:E}, i, s_new) =
    MonteCarloX.delta_observable(sys, Val(:x), i, s_new)
MonteCarloX.modify!(sys::ToyParamagnet, i::Int, s_new::Int8) = (sys.spins[i] = s_new; nothing)
MonteCarloX.partners(::ToyParamagnet, i) = ()

mutable struct CallbackEventSystem
    value::Int
end

@testset "event adapters accept model-owned callbacks" begin
    sys = CallbackEventSystem(1)
    source = SiteEvents(
        sys,
        (s, i, state) -> 1.0;
        n_sites = 1,
        alternatives = (s, i) -> (-s.value,),
        affected = (s, i) -> (),
        apply! = (s, i, state) -> (s.value = state; nothing),
    )
    sampler = KineticSampler(MersenneTwister(3))
    _, event = step!(sampler, source)
    modify!(source, event, time(sampler))
    @test sys.value == -1

    rates = NFoldRates(
        β = 0.2,
        change = (s, obs, i, state) -> state - s.value,
    )
    @test rates(sys, 1, 1) > 0

    model = CallbackEventSystem(0)
    reactions = ReactionEvents(
        model,
        (s, r) -> 1.0;
        n_reactions = 2,
        apply! = (s, r, t) -> (s.value += r == 1 ? 1 : -1; nothing),
    )
    sampler = KineticSampler(MersenneTwister(4))
    _, event = step!(sampler, reactions)
    modify!(reactions, event, time(sampler))
    @test model.value in (-1, 1)
end

@testset "SiteEvents + NFoldRates (n-fold way)" begin
    β, h, N = 0.7, 0.8, 64

    # advance!: the generator is an ordinary event source; observe! sees the pre-jump state.
    sys = ToyParamagnet(ones(Int8, N), h)
    src = SiteEvents(sys, NFoldRates(β=β))
    sampler = KineticSampler(MersenneTwister(1))
    advance!(sampler, src, 100.0; modify! = modify!)                    # thermalize
    acc = zeros(2)                                                   # Σ m·Δt, t_prev
    advance!(sampler, src, 5_000.0;
             modify! = modify!,
             observe! = (s, event, t) -> (acc[1] += (t - acc[2]) * sum(Int, sys.spins);
                                          acc[2] = t; nothing))
    @test abs(acc[1] / acc[2] / N - (-tanh(β * h))) < 0.02

    # Manual loop: the standard KMC pair, state untouched between step! and modify!.
    sys2 = ToyParamagnet(ones(Int8, N), h)
    src2 = SiteEvents(sys2, NFoldRates(BoltzmannEnsemble(β=β); balance=GlauberBalance()))
    sampler2 = KineticSampler(MersenneTwister(2))
    m_dt, t_prev, events_ok = 0.0, 0.0, true
    for _ in 1:200_000
        t, event = step!(sampler2, src2)
        m_dt += (t - t_prev) * sum(Int, sys2.spins)                  # state still pre-jump here
        t_prev = t
        events_ok &= event isa Tuple{Int,Int8}
        modify!(src2, event, t)
    end
    @test events_ok
    @test abs(m_dt / time(sampler2) / N - (-tanh(β * h))) < 0.05
    @test sampler2.steps == 200_000

    # Intrinsic rate rule: a plain callable — uniform flip rate μ regardless of state gives
    # exact mean waiting time 1/(μN) and relaxes the magnetization to zero.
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
    @test abs(time(sampler3) / sampler3.steps - 1 / (μ * N)) < 0.001          # exact Poisson clock

    # Nonlinear ensembles are refused: local rates need logweight linear in ΔE.
    @test_throws ArgumentError NFoldRates(FunctionLogWeight(x -> -x^2))
end

mutable struct MMInfinityQueue
    N::Int
    λ::Float64
    μ::Float64
end

MonteCarloX.nreactions(::MMInfinityQueue) = 2
MonteCarloX.modify!(sys::MMInfinityQueue, r::Int, t) =
    (r == 1 ? (sys.N += 1) : (sys.N -= 1); nothing)

@testset "ReactionEvents (M/M/∞ queue)" begin
    λ, μ = 2.0, 0.25                                                 # stationary ⟨N⟩ = λ/μ = 8
    sys = MMInfinityQueue(0, λ, μ)
    src = ReactionEvents(sys, (s, r) -> r == 1 ? s.λ : s.μ * s.N)
    sampler = KineticSampler(MersenneTwister(7))
    advance!(sampler, src, 50.0; modify! = modify!)                      # thermalize
    acc = zeros(2)
    advance!(sampler, src, 20_000.0;
             modify! = modify!,
             observe! = (s, event, t) -> (acc[1] += (t - acc[2]) * sys.N;
                                          acc[2] = t; nothing))
    @test abs(acc[1] / acc[2] - λ / μ) < 0.15
    @test sampler.steps > 10_000

    # manual step!/modify! loop, and propensities follow the state
    t, event = step!(sampler, src)
    @test event in (1, 2)
    modify!(src, event, t)
    @test total_rate(src) ≈ λ + μ * sys.N
end

@testset "select! (heat bath over the site interface)" begin
    β, h, N = 0.7, 0.8, 64
    sys = ToyParamagnet(ones(Int8, N), h)
    lw = BoltzmannEnsemble(β=β)
    # the system solves its own conditional: both local states, the current one at Δ = 0
    local_states(sys, i) = (sys.spins[i], Int8(-sys.spins[i]))
    conditional(sys, i) = heat_bath_logweights(lw, (0.0, delta_observable(sys, Val(:E), i,
                                                                         Int8(-sys.spins[i]))))
    sampler = GibbsSampler(MersenneTwister(11), conditional)
    heat_bath_update!(sampler, sys) = begin                              # the MCMC template:
        i = rand(sampler.rng, 1:nsites(sys))                             # pick, decide, apply
        s_new = local_states(sys, i)[select!(sampler, sys, i)]
        s_new == sys.spins[i] || modify!(sys, i, s_new)                  # null move: nothing to do
    end
    for _ in 1:20_000                                                # thermalize
        heat_bath_update!(sampler, sys)
    end
    m_sum, nsamp = 0.0, 200_000
    for _ in 1:nsamp
        heat_bath_update!(sampler, sys)
        m_sum += sum(Int, sys.spins)
    end
    @test abs(m_sum / nsamp / N - (-tanh(β * h))) < 0.02
    @test sampler.steps == 220_000

    # decide-only contract: select! returns an index and does NOT modify
    s_before = copy(sys.spins)
    sites = [rand(sampler.rng, 1:N) for _ in 1:200]
    rets = [select!(sampler, sys, i) for i in sites]
    @test sys.spins == s_before
    @test all(k -> k in (1, 2), rets)
    @test any(==(1), rets) && any(==(2), rets)    # the current state and a flip both come up

    # the conditional is formed from differences, so it needs a linear log-weight
    @test_throws ArgumentError heat_bath_logweights(FunctionLogWeight(x -> -x^2), (0.0, 1.0))
end
