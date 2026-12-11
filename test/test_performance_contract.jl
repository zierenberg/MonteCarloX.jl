using MonteCarloX
using Test
using Random

# The accept path is what every sampler goes through, and its speed rests on two structural
# facts rather than on luck: the terms live in a Tuple (so the fold unrolls and nothing
# dispatches dynamically), and no step allocates. Both have been broken by one-line changes
# that passed every other test — `length(unique(observables(lw)))` once cost 800 bytes per
# accept! — so they are asserted here.

function test_terms_are_a_tuple()
    pass = true
    pass &= check(fieldtype(CompositeLogWeight, :terms) <: Tuple, "composite stores a Tuple\n")

    for lw in (LinearLogWeight(-0.5), BinnedLogWeight(0:1.0:4), FunctionLogWeight(x -> -x^2),
               BoxLogWeight(0.0, 1.0), MulticanonicalEnsemble(0:1.0:4),
               WangLandauEnsemble(0:1.0:4), SAMCEnsemble(0:1.0:4),
               BoltzmannEnsemble(:E; β = 0.5) + MulticanonicalEnsemble(:M, 0:1.0:4))
        pass &= check(logweight_terms(lw) isa Tuple, "logweight_terms($(nameof(typeof(lw)))) is a Tuple\n")
    end

    # A Vector of log-weights must not be constructible: it would reintroduce dynamic dispatch.
    threw = try
        CompositeLogWeight([LinearLogWeight(:E, -1.0), LinearLogWeight(:M, -1.0)])
        false
    catch err
        err isa MethodError
    end
    pass &= check(threw, "a Vector of terms is rejected\n")
    return pass
end

# `@allocated` reports the second call, after compilation.
function allocs(f, args...)
    f(args...)
    f(args...)
    return @allocated f(args...)
end

function test_accept_is_allocation_free()
    pass = true
    cases = (
        ("linear, delta",      MetropolisHastingsSampler(Xoshiro(1), BoltzmannEnsemble(β = 0.5)), -1.0),
        ("linear, pair",       MetropolisHastingsSampler(Xoshiro(1), BoltzmannEnsemble(β = 0.5)), 1.0 => 2.0),
        ("composite, 1 obs",   MetropolisHastingsSampler(Xoshiro(1),
                                   BoltzmannEnsemble(:E; β = 0.5) + LinearLogWeight(:E, -0.2)), 1.0 => 2.0),
        ("multicanonical",     MetropolisHastingsSampler(Xoshiro(1), MulticanonicalEnsemble(0:1.0:100)), 50.0 => 51.0),
        ("Wang-Landau",        MetropolisHastingsSampler(Xoshiro(1), WangLandauEnsemble(0:1.0:100)), 50.0 => 51.0),
        ("SAMC",               MetropolisHastingsSampler(Xoshiro(1), SAMCEnsemble(0:1.0:100)), 50.0 => 51.0),
        ("deltas, 2 obs",      MetropolisHastingsSampler(Xoshiro(1),
                                   BoltzmannEnsemble(:E_pair; β = 0.5) + MulticanonicalEnsemble(:M2, 0:1.0:100)),
                               (E_pair = -1.0, M2 = 50.0 => 51.0)),
    )
    for (name, sampler, deltas) in cases
        n = allocs(accept!, sampler, deltas)
        pass &= check(n == 0, "accept! allocates nothing — $name (got $n bytes)\n")
    end
    return pass
end

@testset "Performance contract" begin
    @test test_terms_are_a_tuple()
    @test test_accept_is_allocation_free()
    conditional(s, i) = (states=(-1, 1), logweight=(-0.44 * s[i], 0.44 * s[i]))
    gibbs = GibbsSampler(Xoshiro(1), conditional)
    @test allocs(select!, gibbs, [1, -1], 1) == 0
end
