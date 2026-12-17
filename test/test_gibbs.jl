using MonteCarloX, Random, Distributions, StatsBase, Test

struct GibbsFixedRNG <: AbstractRNG
    value::Float64
end
Random.rand(rng::GibbsFixedRNG) = rng.value

# A system solves its own conditional: it enumerates candidates, says what each would change,
# and maps the index back. MonteCarloX sees only log-weights and returns an index.
struct GibbsTestSite
    value::Int
end
site_states(::GibbsTestSite) = (0, -1, 1)
site_changes(s::GibbsTestSite) = map(v -> v - s.value, site_states(s))

@testset "Gibbs selection from a distribution" begin
    conditional(x, i) = Normal(0.8 * (i == 1 ? x[2] : x[1]), 0.6)
    sampler = GibbsSampler(Xoshiro(42), conditional)
    x = zeros(2)
    chain = Matrix{Float64}(undef, 2, 100_000)
    for k in axes(chain, 2)
        i = rand(sampler.rng, 1:2)
        x[i] = select!(sampler, x, i)          # a distribution yields a value, not an index
        chain[:, k] = x
    end
    @test abs(cor(chain[1, :], chain[2, :]) - 0.8) < 0.04
    @test steps(sampler) == 100_000
    reset!(sampler)
    @test steps(sampler) == 0

    block = GibbsSampler(Xoshiro(1), (state, i) -> MvNormal(zeros(2), [1.0 0.0; 0.0 1.0]))
    @test length(select!(block, nothing, (1, 2))) == 2
    @test steps(block) == 1
end

@testset "heat_bath_logweights" begin
    lw = BoltzmannEnsemble(β = 0.7)
    site = GibbsTestSite(0)
    ws = heat_bath_logweights(lw, site_changes(site))
    @test collect(ws) ≈ [0.0, 0.7, -0.7]                  # the current state's own entry is Δ = 0
    @test all(w -> typeof(w) === Float32,
              heat_bath_logweights(LinearLogWeight(:E, Float32(-0.7)), site_changes(site)))
    @test heat_bath_logweights(lw, (0.0,)) == (-0.0,)      # a single candidate is still a tuple
    @test_throws ArgumentError heat_bath_logweights(x -> -x^2, (0.0, 1.0))   # needs linearity

    sampler = GibbsSampler(Xoshiro(4), (s, i) -> heat_bath_logweights(lw, site_changes(s)))
    n = 50_000
    drawn = [select!(sampler, site, 1) for _ in 1:n]
    probs = exp.([0.0, 0.7, -0.7]); probs ./= sum(probs)
    for (k, p) in enumerate(probs)
        @test count(==(k), drawn) / n ≈ p atol = 0.015
    end
    @test all(k -> site_states(site)[k] in (0, -1, 1), drawn)
end

@testset "Gibbs selection from log-weights" begin
    β, n = 0.44, 10
    states = (-1, 1)
    function conditional(s, i)
        neighbors = s[mod1(i - 1, length(s))] + s[mod1(i + 1, length(s))]
        return (-β * neighbors, β * neighbors)
    end
    rng = Xoshiro(42)
    sampler = GibbsSampler(rng, conditional)
    spins = ones(Int, n)
    before = copy(spins)
    select!(sampler, spins, 1)
    @test spins == before                                  # select! decides, never applies
    reset!(sampler)
    correlation = 0.0
    for k in 1:220_000
        i = rand(rng, eachindex(spins))
        spins[i] = states[select!(sampler, spins, i)]       # the model maps index -> state
        k > 20_000 && (correlation += spins[1] * spins[2])
    end
    t = tanh(β)
    @test correlation / 200_000 ≈ (t + t^(n - 1)) / (1 + t^n) atol = 0.04
    @test steps(sampler) == 220_000

    # boundary draws against a fixed uniform, including integer log-weights
    for (logweights, u, expected) in (
        ((typemax(Int), typemin(Int)), 0.5, 1),
        ((typemax(Int) - 1, typemax(Int)), 0.3, 2),
        ((typemax(UInt), zero(UInt)), 0.5, 1),
        ((zero(UInt), typemax(UInt)), 0.5, 2),
        ((typemax(UInt) - 1, typemax(UInt)), 0.3, 2),
        ((typemin(Int128), typemax(Int128)), 0.5, 2),
        ((0.0, log(3.0)), 0.24, 1),
        ((0.0, log(3.0)), 0.26, 2),
        ((0.0, -log(3.0)), 0.74, 1),
        ((0.0, -log(3.0)), 0.76, 2),
        ((0.0, 1000.0), 0.0, 2),
        ((1000.0, 0.0), 0.5, 1),
        ((-Inf, 0.0), 0.0, 2),
        ((0.0, -Inf), 0.0, 1),
    )
        @test select!(GibbsSampler(GibbsFixedRNG(u), (_, _) -> logweights), nothing, 1) == expected
    end

    weighted = GibbsSampler(rng, (_, _) -> (-Inf, log(3.0), 0.0))
    draws = [select!(weighted, nothing, 1) for _ in 1:20_000]
    @test count(==(1), draws) == 0                         # -Inf is never drawn
    @test count(==(2), draws) / length(draws) ≈ 0.75 atol = 0.02

    for (u, expected) in ((0.0, 1), (0.5, 3), (prevfloat(1.0), 3))
        @test select!(GibbsSampler(GibbsFixedRNG(u), (_, _) -> (0.0, -Inf, 0.0, -Inf)),
                      nothing, 1) == expected
    end

    # rounding: the scan may run past the last candidate that carries weight
    logs = [0.0; fill(log(1e-16), 10_000); -Inf]
    weights = exp.(logs)
    @test prevfloat(1.0) * sum(weights) >= foldl(+, weights)
    @test select!(GibbsSampler(GibbsFixedRNG(prevfloat(1.0)), (_, _) -> logs), nothing, 1) == 1

    binary = GibbsSampler(rng, (_, _) -> (log(3.0), 0.0))
    @test count(==(1), (select!(binary, nothing, 1) for _ in 1:20_000)) / 20_000 ≈ 0.75 atol = 0.02

    for container in ((0.0, 0.0, 0.0), [0.0, 0.0, 0.0])     # tuples and vectors both work
        @test select!(GibbsSampler(rng, (_, _) -> container), nothing, 1) in 1:3
    end

    for n_states in (2, 3), u in (0.1, 0.5, 0.9)            # a common offset cancels
        relative = ntuple(i -> Float64(i), n_states)
        shifted = map(w -> w + 1000, relative)
        @test select!(GibbsSampler(GibbsFixedRNG(u), (_, _) -> relative), nothing, 1) ==
              select!(GibbsSampler(GibbsFixedRNG(u), (_, _) -> shifted), nothing, 1)
    end

    for bad in ((), Float64[], (-Inf,), (-Inf, -Inf), [-Inf, -Inf])
        @test_throws ArgumentError select!(GibbsSampler(Xoshiro(1), (_, _) -> bad), nothing, 1)
    end
end

# A non-interacting paramagnet σᵢ ∈ {−1,+1} with E = h Σσ has the exact equilibrium
# magnetization ⟨σ⟩ = −tanh(βh), which is what pins the heat-bath conditional below.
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
