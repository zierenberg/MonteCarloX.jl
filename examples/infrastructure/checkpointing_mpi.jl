# # Checkpointing with Parallel Chains (MPI)
#
# Demonstrate checkpoint/restore for a multi-chain simulation using MPI.
# Each rank writes its own checkpoint file.  We verify that a run
# interrupted at a checkpoint and then continued produces **identical**
# results to an uninterrupted reference.
#
# Launch with:
# ```bash
# mpiexec -n 4 julia --project docs/src/examples/infrastructure/checkpointing_mpi.jl
# ```
#
# For the threads version, see `checkpointing_threads.jl`.
#
# Key difference from threads: each rank checkpoints independently to its
# own file.  The `MPI.Comm` handle is not serializable, so we checkpoint
# the rank-local `sys` and `alg` and reconstruct the `Population` from a
# fresh backend on restore.

using Random, Test
using MonteCarloX, MPI

# ## System definition

mutable struct System
    x::Float64
end

E(sys::System) = 1/4*(sys.x^2 - 2)^2

function update!(sys::System, alg::AbstractMarkovChainMonteCarlo; δ=0.1)
    x_new = sys.x + δ * randn(alg.rng)
    accept!(alg, E(sys) => E(System(x_new))) && (sys.x = x_new)
end
nothing #hide

# ## Parameters
const CI_MODE = get(ENV, "MCX_SMOKE", get(ENV, "MCX_CI", "false")) == "true"

n_total = CI_MODE ? 100 : 1000
n_sweep = 10
n_half  = n_total ÷ 2

seed = 42
β    = 2.0

backend = init(:MPI)

# ## Checkpoint directory
#
# On HPC, set `MCX_RUN_DIR` to a job-specific path (e.g. containing
# `SLURM_JOB_ID`).  Each rank writes its own checkpoint file.
run_dir   = get(ENV, "MCX_RUN_DIR", tempdir())
ckpt_file = joinpath(run_dir, "ckpt_rank$(rank(backend)).mcx")
print("Rank $(rank(backend))) with checkpoint file: $(ckpt_file)\n")

# ## Reference run (uninterrupted)
nchains  = size(backend)
ref_algs = [MetropolisAlgorithm(Xoshiro(seed + i), BoltzmannEnsemble(β=β))
            for i in distribute(nchains, backend)]
ref_sys  = [System(0.0) for _ in distribute(nchains, backend)]
ref_pop  = Population(backend, ref_algs, ref_sys)
ref_xs   = Vector{Float64}(undef, n_total)

with_parallel(ref_pop) do i, sys, alg
    for j in 1:n_total
        for _ in 1:n_sweep; update!(sys, alg); end
        ref_xs[j] = sys.x
    end
end

on_root(ref_pop) do i, sys, alg
    println("Reference run: $(nchains) ranks × $(n_total) samples")
end

# ## Checkpointed run
#
# With MPI, each rank owns its members.  Each rank writes its own checkpoint file, holding only
# its local algorithms and systems: the `Population` is rebuilt from a fresh backend on restore,
# because MPI communicators are not serializable.

# ### First half
alg_list = [MetropolisAlgorithm(Xoshiro(seed + i), BoltzmannEnsemble(β=β))
            for i in distribute(nchains, backend)]
sys_list = [System(0.0) for _ in distribute(nchains, backend)]
pop      = Population(backend, alg_list, sys_list)

ckpt    = init_checkpoint(ckpt_file, (sys=sys_list, alg=alg_list, sample=0))
ckpt_xs = Vector{Float64}(undef, n_total)

with_parallel(pop) do i, sys, alg
    for j in 1:n_half
        for _ in 1:n_sweep; update!(sys, alg); end
        ckpt_xs[j] = sys.x
    end
end

checkpoint!(ckpt; sample=n_half)

on_root(pop) do i, sys, alg
    println("Checkpoint written at sample $(n_half)")
end

@assert ckpt_xs[1:n_half] == ref_xs[1:n_half] "First half must match reference on rank $(rank(backend))"

# ### Destroy and restore
#
# Each rank restores its own checkpoint file independently; the `Population` is rebuilt from
# the existing backend.
ckpt     = restore_checkpoint(ckpt_file)
sys_list = ckpt.sys
alg_list = ckpt.alg
start    = ckpt.sample + 1
pop      = Population(backend, alg_list, sys_list)

on_root(pop) do i, sys, alg
    println("Restored from checkpoint: sample=$(ckpt.sample)")
end

# ### Second half

with_parallel(pop) do i, sys, alg
    for j in start:n_total
        for _ in 1:n_sweep; update!(sys, alg); end
        ckpt_xs[j] = sys.x
    end
end

finalize!(ckpt)

on_root(pop) do i, sys, alg
    println("Resumed run complete: $(nchains) ranks × $(n_total) samples")
end

# ## Verify identical trajectories
#
# Each rank verifies its own trajectory independently.

@assert ckpt_xs == ref_xs "Checkpointed run must exactly match reference on rank $(rank(backend))"

on_root(pop) do i, sys, alg
    println("✓ Checkpointed trajectory is identical to uninterrupted reference.")
end

finalize!(backend)
