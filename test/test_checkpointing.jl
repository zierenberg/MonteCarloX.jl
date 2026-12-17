using MonteCarloX
using Random
using StatsBase
using Test
using Serialization

function _tmp_checkpoint_file(prefix="mcx_")
    joinpath(tempdir(), "$(prefix)_$(abs(rand(Int))).ckpt")
end

function test_checkpoint_restore_importance_sampling()
    pass = true

    heat_bath_two_state(state, i) = heat_bath_logweights(BoltzmannEnsemble(β = 0.5), (0.0, -1.0))
    for (name, sampler) in [
        ("MarkovChainMonteCarlo", MetropolisSampler(MersenneTwister(1), x -> -0.5x^2)),
        ("Metropolis",         MetropolisSampler(MersenneTwister(2), BoltzmannEnsemble(β=0.5))),
        ("Gibbs",      GibbsSampler(MersenneTwister(3), heat_bath_two_state)),
    ]
        sampler.steps = 100
        hasproperty(sampler, :accepted) && (sampler.accepted = 42)
        next_rand = rand(copy(sampler.rng))

        file = _tmp_checkpoint_file(name)
        ckpt = init_checkpoint(file, (sampler=sampler, sweep=100))
        pass &= check(isfile(file), "$name: checkpoint file created\n")

        ckpt2 = restore_checkpoint(file)
        pass &= check(ckpt2.sweep == 100, "$name: sweep restored\n")
        pass &= check(rand(ckpt2.sampler.rng) == next_rand, "$name: rng restored\n")

        finalize!(ckpt)
        pass &= check(!isfile(file), "$name: finalize! cleans up\n")
    end

    return pass
end

function test_checkpoint_restore_ensembles()
    pass = true

    # Multicanonical ensemble: logweight + histogram
    muca_sampler = MetropolisSampler(MersenneTwister(2), MulticanonicalEnsemble(0:10))
    ens_muca = logweight(muca_sampler)
    values(logweight(ens_muca)) .= 0:10
    values(MonteCarloX.histogram(ens_muca)) .= 2 .* (0:10)

    file = _tmp_checkpoint_file("ens")
    ckpt = init_checkpoint(file, (sampler=muca_sampler, sweep=0))
    ckpt2 = restore_checkpoint(file)
    pass &= check(logweight(ckpt2.sampler) == ens_muca, "muca ensemble restored\n")
    finalize!(ckpt)

    # WangLandau ensemble: logweight + logf
    wl_sampler = MetropolisSampler(MersenneTwister(3), WangLandauEnsemble(0:5; logf=2.0))
    ens_wl = logweight(wl_sampler)
    values(logweight(ens_wl)) .= [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    set_gain!(ens_wl, 1.5)

    file = _tmp_checkpoint_file("ens")
    ckpt = init_checkpoint(file, (sampler=wl_sampler, sweep=0))
    ckpt2 = restore_checkpoint(file)
    pass &= check(logweight(ckpt2.sampler) == ens_wl, "wl ensemble restored\n")
    finalize!(ckpt)

    return pass
end

function test_checkpoint_restore_kmc()
    sampler = KineticSampler(MersenneTwister(5))
    sampler.steps = 42
    set_time!(sampler, 3.14)

    file = _tmp_checkpoint_file("kmc")
    ckpt = init_checkpoint(file, (sampler=sampler, step=42))
    ckpt2 = restore_checkpoint(file)

    pass = check(ckpt2.sampler == sampler, "KMC sampler restored\n")

    finalize!(ckpt)
    return pass
end

function test_checkpoint_override()
    rng = MersenneTwister(7)
    sampler = MetropolisSampler(rng, x -> -x^2)

    file = _tmp_checkpoint_file("override")
    ckpt = init_checkpoint(file, (sampler=sampler, sweep=0))

    # checkpoint with sweep override
    checkpoint!(ckpt; sweep=1)

    ckpt2 = restore_checkpoint(file)
    pass = check(ckpt2.sweep == 1, "checkpoint override wrote updated sweep\n")

    finalize!(ckpt)
    return pass
end

function test_deterministic_restart()
    # Reference: single uninterrupted run of 2000 steps
    rng_ref = MersenneTwister(42)
    sampler_ref = MetropolisSampler(rng_ref, x -> -0.5x^2)
    x_ref   = 0.0
    step    = 1.0
    samples_ref = Float64[]
    for i in 1:2000
        x_new = x_ref + randn(sampler_ref.rng) * step
        x_ref = accept!(sampler_ref, x_ref => x_new) ? x_new : x_ref
        i > 1000 && push!(samples_ref, x_ref)
    end

    # Checkpointed run: 1000 steps -> checkpoint -> restore -> 1000 more
    rng_chk = MersenneTwister(42)
    sampler_chk = MetropolisSampler(rng_chk, x -> -0.5x^2)
    x_chk   = 0.0
    for _ in 1:1000
        x_new = x_chk + randn(sampler_chk.rng) * step
        x_chk = accept!(sampler_chk, x_chk => x_new) ? x_new : x_chk
    end

    file = _tmp_checkpoint_file("det")
    # Checkpoint the RNG separately so we can reconstruct the sampler
    # with a fresh callable (anonymous functions cannot survive serialize
    # round-trips due to world-age issues).
    ckpt = init_checkpoint(file, (rng=copy(sampler_chk.rng), x=x_chk,
                                   steps=sampler_chk.steps, accepted=sampler_chk.accepted, sweep=1000))

    ckpt2 = restore_checkpoint(file)
    sampler_chk = MetropolisSampler(ckpt2.rng, x -> -0.5x^2)
    sampler_chk.steps    = ckpt2.steps
    sampler_chk.accepted = ckpt2.accepted
    x_chk   = ckpt2.x

    samples_chk = Float64[]
    for _ in 1:1000
        x_new = x_chk + randn(sampler_chk.rng) * step
        x_chk = accept!(sampler_chk, x_chk => x_new) ? x_new : x_chk
        push!(samples_chk, x_chk)
    end

    pass = samples_ref == samples_chk
    check(pass, "deterministic restart produces identical trajectory\n")

    finalize!(ckpt)
    return pass
end

@testset "Checkpointing: checkpoint / restore" begin
    @test test_checkpoint_restore_importance_sampling()
    @test test_checkpoint_restore_ensembles()
    @test test_checkpoint_restore_kmc()
    @test test_checkpoint_override()
    @test test_deterministic_restart()
end
