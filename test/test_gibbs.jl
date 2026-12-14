using MonteCarloX, Random, Distributions, StatsBase, Test

struct GibbsTestSite
    value::Int
end
MonteCarloX.local_state(s::GibbsTestSite, i) = s.value
MonteCarloX.local_alternatives(s::GibbsTestSite, i) = Tuple(filter(!=(s.value), (-1, 0, 1)))
function MonteCarloX.delta_observable(s::GibbsTestSite, ::Val{:E}, i, value)
    value == s.value && error("current value must not require a delta")
    return value - s.value
end

struct GibbsSingleSite end
MonteCarloX.local_state(::GibbsSingleSite, i) = 1
MonteCarloX.local_alternatives(::GibbsSingleSite, i) = ()

struct GibbsFixedRNG <: AbstractRNG
    value::Float64
end
Random.rand(rng::GibbsFixedRNG) = rng.value

mutable struct CallbackHeatBathSite
    value::Int
end

@testset "Heat bath accepts model-owned callbacks" begin
    sys = CallbackHeatBathSite(1)
    lw = BoltzmannEnsemble(β=0.2)
    conditional = HeatBathConditional(
        lw;
        current = (s, i) -> s.value,
        alternatives = (s, i) -> (-s.value,),
        change = (s, obs, i, value) -> -2 * s.value,
    )
    @test conditional(sys, 1).states == (1, -1)

    sampler = HeatBathSampler(MersenneTwister(9), lw)
    selected = select!(sampler, (-1,), (-2 * sys.value,))
    @test selected === nothing || selected == -1
end

@testset "Gibbs selection" begin
    conditional(x, i) = Normal(0.8 * (i == 1 ? x[2] : x[1]), 0.6)
    sampler = GibbsSampler(Xoshiro(42), conditional)
    x = zeros(2)
    chain = Matrix{Float64}(undef, 2, 100_000)
    for k in axes(chain, 2)
        i = rand(sampler.rng, 1:2)
        x[i] = select!(sampler, x, i)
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

@testset "Local heat-bath conditional" begin
    lw = BoltzmannEnsemble(β=0.7)
    conditional = HeatBathConditional(lw)
    site = GibbsTestSite(0)
    result = conditional(site, 1)
    @test result.states == (0, -1, 1)
    @test collect(result.logweight) ≈ [0.0, 0.7, -0.7]
    float_conditional = HeatBathConditional(LinearLogWeight(:E, Float32(-0.7)))
    @test all(w -> typeof(w) === Float32, float_conditional(site, 1).logweight)
    singleton = HeatBathConditional(lw)
    @test select!(GibbsSampler(Xoshiro(1), singleton), GibbsSingleSite(), 1) == 1
    @test_throws ArgumentError HeatBathConditional(x -> -x^2)
    gibbs = GibbsSampler(Xoshiro(4), conditional)
    heatbath = HeatBathSampler(Xoshiro(5), lw)
    n = 50_000
    g = [select!(gibbs, site, 1) for _ in 1:n]
    h = [something(select!(heatbath, site, 1), site.value) for _ in 1:n]
    probs = exp.([0.0, 0.7, -0.7])
    probs ./= sum(probs)
    for (state, p) in zip((0, -1, 1), probs)
        @test count(==(state), g) / n ≈ p atol=0.015
        @test count(==(state), h) / n ≈ p atol=0.015
    end
end

@testset "Gibbs discrete conditionals" begin
    β, n = 0.44, 10
    function conditional(s, i)
        neighbors = s[mod1(i - 1, length(s))] + s[mod1(i + 1, length(s))]
        return (states=(-1, 1), logweight=(-β * neighbors, β * neighbors))
    end
    rng = Xoshiro(42)
    sampler = GibbsSampler(rng, conditional)
    spins = ones(Int, n)
    before = copy(spins)
    select!(sampler, spins, 1)
    @test spins == before
    reset!(sampler)
    correlation = 0.0
    for k in 1:220_000
        i = rand(rng, eachindex(spins))
        selected = select!(sampler, spins, i)
        spins[i] = selected
        k > 20_000 && (correlation += spins[1] * spins[2])
    end
    t = tanh(β)
    @test correlation / 200_000 ≈ (t + t^(n-1)) / (1 + t^n) atol=0.04
    @test steps(sampler) == 220_000
    @test select!(GibbsSampler(rng, (_, _) -> (states=[4, 5], logweight=[-Inf, 1000.0])), nothing, 1) == 5
    @test select!(GibbsSampler(rng, (_, _) -> (states=(4, 5), logweight=(1000.0, -Inf))), nothing, 1) == 4
    @test select!(GibbsSampler(rng, (_, _) -> (states=(4, 5), logweight=(-Inf, 1000.0))), nothing, 1) == 5
    @test select!(GibbsSampler(rng, (_, _) -> (states=(4, 5), logweight=(typemin(Int), typemax(Int)))), nothing, 1) == 5
    for (logweight, u, expected) in (
        ((typemax(Int), typemin(Int)), 0.5, :first),
        ((typemax(Int) - 1, typemax(Int)), 0.3, :second),
        ((typemax(UInt), zero(UInt)), 0.5, :first),
        ((zero(UInt), typemax(UInt)), 0.5, :second),
        ((typemax(UInt) - 1, typemax(UInt)), 0.3, :second),
        ((typemin(Int128), typemax(Int128)), 0.5, :second),
    )
        sampler = GibbsSampler(GibbsFixedRNG(u),
            (_, _) -> (states=(:first, :second), logweight=logweight))
        @test select!(sampler, nothing, 1) == expected
    end
    for (logweight, u, expected) in (
        ((0.0, log(3.0)), 0.24, :first),
        ((0.0, log(3.0)), 0.26, :second),
        ((0.0, -log(3.0)), 0.74, :first),
        ((0.0, -log(3.0)), 0.76, :second),
        ((0.0, 1000.0), 0.0, :second),
        ((1000.0, 0.0), 0.5, :first),
        ((-Inf, 0.0), 0.0, :second),
        ((0.0, -Inf), 0.0, :first),
    )
        sampler = GibbsSampler(GibbsFixedRNG(u),
            (_, _) -> (states=(:first, :second), logweight=logweight))
        @test select!(sampler, nothing, 1) == expected
    end
    weighted = GibbsSampler(rng, (_, _) -> (states=(:a, :b, :c), logweight=(-Inf, log(3.0), 0.0)))
    draws = [select!(weighted, nothing, 1) for _ in 1:20_000]
    @test count(==(:a), draws) == 0
    @test count(==(:b), draws) / length(draws) ≈ 0.75 atol=0.02
    for (u, expected) in ((0.0, :a), (0.5, :b), (prevfloat(1.0), :b))
        sampler = GibbsSampler(GibbsFixedRNG(u),
            (_, _) -> (states=(:a, :zero, :b, :last), logweight=(0.0, -Inf, 0.0, -Inf)))
        @test select!(sampler, nothing, 1) == expected
    end
    logs = [0.0; fill(log(1e-16), 10_000); -Inf]
    weights = exp.(logs)
    @test prevfloat(1.0) * sum(weights) >= foldl(+, weights)
    fallback = GibbsSampler(GibbsFixedRNG(prevfloat(1.0)),
        (_, _) -> (states=collect(eachindex(logs)), logweight=logs))
    @test select!(fallback, nothing, 1) == 1
    binary = GibbsSampler(rng, (_, _) -> (states=(:a, :b), logweight=(log(3.0), 0.0)))
    @test count(==(:a), (select!(binary, nothing, 1) for _ in 1:20_000)) / 20_000 ≈ 0.75 atol=0.02
    for (states, weights) in (((1, 2, 3), (0.0, 0.0, 0.0)),
                              ((1, 2, 3), [0.0, 0.0, 0.0]),
                              ([1, 2, 3], (0.0, 0.0, 0.0)),
                              ([1, 2, 3], [0.0, 0.0, 0.0]))
        sampler = GibbsSampler(rng, (_, _) -> (states=states, logweight=weights))
        @test select!(sampler, nothing, 1) in states
    end
    for states in ((:a, :b), (:a, :b, :c)), u in (0.1, 0.5, 0.9)
        relative = ntuple(i -> Float64(i), length(states))
        shifted = map(w -> w + 1000, relative)
        base = GibbsSampler(GibbsFixedRNG(u), (_, _) -> (; states, logweight=relative))
        offset = GibbsSampler(GibbsFixedRNG(u), (_, _) -> (; states, logweight=shifted))
        @test select!(base, nothing, 1) == select!(offset, nothing, 1)
    end
    for bad in ((states=(), logweight=()),
                (states=Int[], logweight=Float64[]),
                (states=(1,), logweight=(0.0, 1.0)),
                (states=(1,), logweight=(-Inf,)),
                (states=(1,), logweight=(Inf,)),
                (states=(1,), logweight=(NaN,)),
                (states=(1, 2), logweight=(-Inf, -Inf)),
                (states=(1, 2), logweight=(NaN, 0.0)),
                (states=(1, 2), logweight=(0.0, NaN)),
                (states=(1, 2), logweight=(Inf, 0.0)),
                (states=(1, 2), logweight=(0.0, Inf)),
                (states=[1, 2, 3], logweight=[NaN, 0.0, -Inf]),
                (states=[1, 2, 3], logweight=[0.0, -Inf, NaN]),
                (states=[1, 2, 3], logweight=[0.0, Inf, -Inf]),
                (states=[1, 2, 3], logweight=[-Inf, -Inf, -Inf]))
        broken = GibbsSampler(rng, (_, _) -> bad)
        @test_throws ArgumentError select!(broken, nothing, 1)
        @test steps(broken) == 0
    end
end
