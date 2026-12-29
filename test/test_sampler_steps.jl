using MonteCarloX
using Random
using Test

function test_sampler_steps_interface()
    # `steps` reads the field every driver must carry; a driver without one is a FieldError
    # naming the missing field.
    @eval begin
        struct _DummyAlg <: AbstractSampler end
        @test_throws FieldError steps(_DummyAlg())
    end

    metro = MetropolisSampler(Xoshiro(1), BoltzmannEnsemble(β=1.0))
    @test steps(metro) == 0
    accept!(metro, 1.0 => 0.0)
    @test steps(metro) == 1

    glauber = GlauberSampler(Xoshiro(2), BoltzmannEnsemble(β=1.0))
    @test steps(glauber) == 0
    accept_logratio!(glauber, 1.0)              # raw primitive takes logR directly
    @test steps(glauber) == 1

    gibbs = GibbsSampler(Xoshiro(3), (state, i) -> (0.0, -1.0))
    @test steps(gibbs) == 0
    select!(gibbs, nothing, 1)
    @test steps(gibbs) == 1

    kmc = KineticSampler(Xoshiro(4))
    @test steps(kmc) == 0
end

@testset "Sampler steps interface" begin
    test_sampler_steps_interface()
end
