using MonteCarloX
using Random
using Test

function test_algorithm_steps_interface()
    pass = true

    # `steps` reads the field every driver must carry; a driver without one is a FieldError
    # naming the missing field.
    @eval begin
        struct _DummyAlg <: AbstractAlgorithm end
        @test_throws FieldError steps(_DummyAlg())
    end

    alg_metro = MetropolisAlgorithm(Xoshiro(1), BoltzmannEnsemble(β=1.0))
    pass &= check(steps(alg_metro) == 0, "Metropolis steps starts at 0\n")
    accept!(alg_metro, 1.0 => 0.0)
    pass &= check(steps(alg_metro) == 1, "Metropolis steps increments\n")

    alg_glauber = GlauberAlgorithm(Xoshiro(2), BoltzmannEnsemble(β=1.0))
    pass &= check(steps(alg_glauber) == 0, "Glauber steps starts at 0\n")
    accept_logratio!(alg_glauber, 1.0)              # raw primitive takes logR directly
    pass &= check(steps(alg_glauber) == 1, "Glauber steps increments\n")

    alg_heat = HeatBathAlgorithm(Xoshiro(3), BoltzmannEnsemble(β=1.0))
    pass &= check(steps(alg_heat) == 0, "HeatBath steps starts at 0\n")
    alg_heat.steps += 1
    pass &= check(steps(alg_heat) == 1, "HeatBath steps readable\n")

    alg_gillespie = Gillespie(Xoshiro(4))
    pass &= check(steps(alg_gillespie) == 0, "Gillespie steps starts at 0\n")

    return pass
end

@testset "Algorithm steps interface" begin
    @test test_algorithm_steps_interface()
end
