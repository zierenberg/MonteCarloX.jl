# Checkpointing

Long-running simulations — especially on HPC clusters with job time limits — need to save
their state and resume after an interruption. MonteCarloX provides a small checkpoint API
built on Julia's `Serialization`: a [`CheckpointSession`](@ref) holds a file path and a set
of linked objects that are serialized together on every [`checkpoint!`](@ref).

The split to keep in mind is **linked objects** versus **metadata**. Objects passed in the
named tuple at `init_checkpoint` are tracked for the lifetime of the session — they are
re-serialized as they stand at each call. Keyword arguments are per-call overrides, which is
how a progress counter advances without anything mutating the stored tuple.

## Lifecycle

```@setup ckpt
using Random, MonteCarloX
mutable struct Position
    x :: Float64
end
sys     = Position(0.0)
sampler = MetropolisSampler(Xoshiro(42), BoltzmannEnsemble(β = 2.0))
obs     = Measurements((x = (s -> s.x),))
sweep, sample, nchains = 100, 0, 4
run_dir   = mktempdir()
ckpt_file = joinpath(run_dir, "ckpt.mcx")
```

```@example ckpt
using MonteCarloX

# 1. Create the session — this already writes an initial checkpoint
ckpt = init_checkpoint(ckpt_file, (sys = sys, sampler = sampler); sweep = 0)

# 2. Inside the loop — rolling checkpoints
checkpoint!(ckpt; sweep = sweep)

# 3. On restart — restore, and continue from where it stopped
ckpt  = restore_checkpoint(ckpt_file)
sys, sampler = ckpt.sys, ckpt.sampler
start = ckpt.sweep + 1

# 4. After successful completion — clean up
finalize!(ckpt)
```

Restored fields are read straight off the session: `ckpt.sys`, `ckpt.sampler`, `ckpt.sweep`.
The file is written atomically (write to `.tmp`, then rename), so a crash *during* a write
never corrupts the previous checkpoint — the worst case is losing the interval since the last
successful one.

`init_checkpoint` creates the parent directory, and also accepts a bare state or no file at
all (defaulting to a temporary directory), which is convenient in tests.

## What to store

Store the objects that *are* the simulation state. For a Markov chain that is the system and
the sampler — and the sampler is the important one, because **it carries the RNG**.
Serializing it means a restart continues the random stream rather than replaying it, so a
restarted run is statistically a continuation rather than a partially repeated chain.

An adaptive target is part of the sampler, so a multicanonical or Wang–Landau weight, its
visit histogram, and its current gain are all captured by storing the sampler. Measurement
containers are not — add them explicitly if the trace itself should survive a restart:

```@example ckpt
ckpt = init_checkpoint(ckpt_file, (sys = sys, sampler = sampler, obs = obs); sweep = 0)
```

## Parallel chains with threads

Threads share memory, so the whole [`Population`](@ref) plus its systems can go into one
checkpoint:

```@example ckpt
backend  = init(:threads)
samplers_local = [MetropolisSampler(Xoshiro(42 + i), BoltzmannEnsemble(β = 2.0))
                  for i in distribute(nchains, backend)]
sys_list = [Position(0.0) for _ in distribute(nchains, backend)]
pop      = Population(backend, samplers_local, sys_list)

ckpt = init_checkpoint(ckpt_file, (sys = sys_list, pop = pop); sample = 0)
checkpoint!(ckpt; sample = sample)

ckpt     = restore_checkpoint(ckpt_file)
pop      = ckpt.pop
sys_list = ckpt.sys
start    = ckpt.sample + 1
```

## Parallel chains with MPI

Each rank writes **its own** file, and the `Population` is rebuilt from a fresh backend on
restore — MPI communicators are not serializable, so the backend cannot be part of the
snapshot:

```julia
backend  = init(:MPI)
nchains  = size(backend)
samplers_local = [MetropolisSampler(Xoshiro(42 + i), BoltzmannEnsemble(β = 2.0))
                  for i in distribute(nchains, backend)]
sys_list = [System(0.0) for _ in distribute(nchains, backend)]
pop      = Population(backend, samplers_local, sys_list)

ckpt_file = joinpath(run_dir, "ckpt_rank$(rank(backend)).mcx")
ckpt = init_checkpoint(ckpt_file, (sys = sys_list, sampler = samplers_local); sample = 0)

# On restart
ckpt           = restore_checkpoint(ckpt_file)
sys_list       = ckpt.sys
samplers_local = ckpt.sampler
pop            = Population(backend, samplers_local, sys_list)   # rebuilt, not restored
start          = ckpt.sample + 1
```

Store the *local* members only, as above. Per-rank files also mean a restart must use the
same number of ranks; a different rank count needs a reshard, which this API does not do for
you.

## On a cluster

Point the checkpoint at a job-specific directory so concurrent jobs cannot overwrite one
another:

```julia
run_dir   = get(ENV, "MCX_RUN_DIR", mktempdir())
ckpt_file = joinpath(run_dir, "ckpt.mcx")
```

Checkpoint on an interval that trades rewritten work against I/O — a few minutes of
simulation is a common choice — and call [`finalize!`](@ref) only on a *successful* exit, so
an abnormal one leaves the file in place to resume from.

Serialization is Julia-version- and type-dependent: a checkpoint is a resume mechanism for
one code version, not an archival data format. Write results you intend to keep as data.

## Worked examples

- [Checkpointing](../generated/checkpointing.md) — the single-chain lifecycle end to end,
  with the interrupted run verified against an uninterrupted reference.
- [Checkpointing (Ising 2D)](../generated/checkpoint_Ising2D.md) — the same on a production
  spin system.

The threads and MPI variants ship as standalone scripts rather than rendered pages, so they
can be copied and submitted as-is: `examples/infrastructure/checkpointing_threads.jl` and
`checkpointing_mpi.jl`.

## API reference

```@docs
CheckpointSession
init_checkpoint
checkpoint!
restore_checkpoint
finalize!(ckpt::CheckpointSession)
```
