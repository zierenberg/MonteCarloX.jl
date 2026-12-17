using MonteCarloX
using Random
using Test

function test_sampler_steps_interface()
    pass = true

    # `steps` reads the field every driver must carry; a driver without one is a FieldError
    # naming the missing field.
    @eval begin
        struct _DummyAlg <: AbstractSampler end
        @test_throws FieldError steps(_DummyAlg())
    end

    metro = MetropolisSampler(Xoshiro(1), BoltzmannEnsemble(β=1.0))
    pass &= check(steps(metro) == 0, "Metropolis steps starts at 0\n")
    accept!(metro, 1.0 => 0.0)
    pass &= check(steps(metro) == 1, "Metropolis steps increments\n")

    glauber = GlauberSampler(Xoshiro(2), BoltzmannEnsemble(β=1.0))
    pass &= check(steps(glauber) == 0, "Glauber steps starts at 0\n")
    accept_logratio!(glauber, 1.0)              # raw primitive takes logR directly
    pass &= check(steps(glauber) == 1, "Glauber steps increments\n")

    gibbs = GibbsSampler(Xoshiro(3), (state, i) -> (0.0, -1.0))
    pass &= check(steps(gibbs) == 0, "Gibbs steps starts at 0\n")
    select!(gibbs, nothing, 1)
    pass &= check(steps(gibbs) == 1, "Gibbs steps increments\n")

    kmc = KineticSampler(Xoshiro(4))
    pass &= check(steps(kmc) == 0, "KineticSampler steps starts at 0\n")

    return pass
end

@testset "Sampler steps interface" begin
    @test test_sampler_steps_interface()
end
