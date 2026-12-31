# Populations

A [`Population`](@ref) coordinates several target–sampler pairs and their systems. It is not
another sampler. It supplies member execution, target exchange, reduction, gathering, and
broadcasting over a common backend.

`init(:threads)` runs members with Julia threads; `init(:mpi)` distributes them across MPI
ranks. The same population code describes the algorithm on either backend, while all ranks must
participate in collective operations.

## Member execution

Create one sampler/system pair per member and run their model-owned update loops:

```julia
pop = Population(init(:threads), 4) do i
    sampler = MetropolisSampler(Xoshiro(i), BoltzmannEnsemble(β = βs[i]))
    system = model_specific_system()
    (sampler, system)
end

with_parallel(pop) do i, system, sampler
    model_specific_sweep!(system, sampler)
end
```

Names prefixed `model_specific_` are placeholders: the model supplies them, and MonteCarloX
prescribes neither their names nor their signatures.

`with_parallel` coordinates execution only. The model still owns the state transition. Plain
accessors such as `members`, `indices`, `samplers`, and `systems` do not communicate; explicit
collectives do.

## Replica exchange and parallel tempering

Members sample different targets, usually a schedule of temperatures or interpolation
parameters. After local evolution, adjacent members exchange their log-weights:

```julia
with_parallel(pop) do _, system, sampler
    model_specific_sweep!(system, sampler)
end
exchange!(pop, model_specific_observable)
```

`exchange!` moves targets between members, not system states. Record `indices(pop)` as each
sample's label, gather the `(labels, values)` pairs in one collective, and sort them afterwards
with [`sort_samples`](@ref).

This one pattern supports:

- parallel tempering with `BoltzmannEnsemble` targets;
- Hamiltonian or likelihood tempering with parameterized log-weights;
- replica exchange between compatible generalized-ensemble targets.

See [Replica exchange](catalogue/replica_exchange.md).

## Parallel multicanonical

Several members sample under the same adaptive target and pool their visit statistics. The root
refines one copy of the log-weight, then broadcasts it to every member:

```julia
with_parallel(pop) do _, system, sampler
    model_specific_sweep!(system, sampler)
end
merge_statistics!(pop)
on_root(pop) do _, _, sampler
    adapt!(logweight(sampler))
end
distribute_logweight!(pop)
```

`merge_statistics!` and `distribute_logweight!` wrap the corresponding reductions and broadcast
operations. `with_parallel(pop; combine=...)` provides a population-wide logical answer for
convergence or coverage tests.

See [Parallel multicanonical](catalogue/parallel_multicanonical.md).

## Replica-exchange Wang–Landau

Members can carry Wang–Landau targets over different windows. They remain ordinary target–sampler
pairs coordinated by a population: each member evolves and adapts its own window, exchanges can
help configurations cross window boundaries, and [`wham`](@ref) combines the gathered member
histograms and sources into one density-of-states estimate over the sampled union.

```julia
with_parallel(pop) do _, system, sampler
    model_specific_sweep!(system, sampler)
end
exchange!(pop, model_specific_observable)

hs = gather_to_root(pop, [MonteCarloX.histogram(s) for s in samplers(pop)])
ws = gather_to_root(pop, [logweight(s) for s in samplers(pop)])
if is_root(pop)                       # only the root holds the gathered statistics
    logdos_coordinate, logdos = wham(hs, ws)
end
```

Window definitions and overlap remain algorithm configuration; WHAM is the analysis step that
joins the resulting statistics. This is a supported composition of current primitives rather
than a separate population type.

## Population annealing — under development

Population annealing will coordinate members through a target schedule and resampling:

1. Start every member at a target on the schedule.
2. Evolve each target–sampler pair independently.
3. Compute stable, normalized offspring weights for the next target.
4. Resample parent states and copy them into the next generation.
5. Update every member's target and continue the schedule.

For a Boltzmann schedule, the unnormalized offspring weight from ``\beta`` to ``\beta'`` is
```math
w_i \propto \exp[-(\beta'-\beta)E_i].
```

The algorithm should preserve:

- independent copies when a parent is selected more than once;
- independent offspring random streams;
- transfer of model state and caches across backends;
- updated sampler targets without stale schedule state;
- ancestry information for uncertainty estimates.

`Population` already supplies member execution and backend coordination. The missing primitive
is a backend-independent resampling/copy collective that can transfer selected member states.

## Collective behavior

Population operations divide into:

| Operation | Meaning |
|---|---|
| local access | `members`, `indices`, `samplers`, `systems` |
| member execution | `with_parallel` |
| reduction | `reduce_to_root!`, `merge_statistics!` (per member), `with_parallel(f, pop; combine)` (per-member value), `exchange_statistics(pop; pooled = true)` (per schedule pair) |
| broadcast | `broadcast_from_root!`, `distribute_logweight!` |
| gathering | `gather_to_root` |
| target exchange | `exchange!` |

All ranks must call MPI collectives. Accessors may be used locally without collective
participation.

## API reference

### Population

```@docs
Population
distribute
members
with_parallel
indices
samplers
systems
on_root
size
rank
is_root
reset!(pop::Population)
```

### Collectives

```@docs
reduce_to_root!
broadcast_from_root!
gather_to_root
merge_statistics!(pop::Population)
distribute_logweight!
resample!
```

### Backends

```@docs
ThreadsBackend
MPIBackend
init
finalize!(backend::MPIBackend)
```

### Exchange and schedule

```@docs
exchange!
exchange_statistics
optimize_exchange_interval!
```
