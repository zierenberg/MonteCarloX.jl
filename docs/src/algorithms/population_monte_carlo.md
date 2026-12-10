# Populations

A [`Population`](@ref) coordinates multiple sampler/system pairs. For example, replica
exchange swaps targets between members; parallel multicanonical sampling combines their
statistics. A population is separate from the backend that executes its members.

```julia
using Random, MonteCarloX, MCXSpins

function replica_step()
    βs = [0.3, 0.4, 0.5, 0.6]
    pop = Population(init(:threads), length(βs)) do i
        sampler = MetropolisSampler(Xoshiro(i), BoltzmannEnsemble(β=βs[i]))
        sys = IsingSystem([8, 8])
        (sampler, sys)
    end
    with_parallel(pop) do i, sys, sampler
        for _ in 1:length(sys.spins)
            spin_flip!(sys, sampler)
        end
    end
    exchange!(pop, energy)
    return pop
end
```

This is one illustrative sweep and exchange, not an equilibrated simulation. When
measuring by temperature, label measurements with `indices(pop)` and regroup them after
exchange. See the complete [parallel tempering example](../generated/pt_Ising2D.md).

`init(:threads)` can run on one or several Julia threads; `init(:mpi)` distributes
members across MPI ranks. All ranks must participate in MPI collectives.

## Population annealing: design

Population annealing is a natural use of `Population`: evolve members at one
temperature, then resample their systems when the temperature changes. For a
Boltzmann target, the unnormalized offspring weight of member `i` is
`exp(-(β_new - β_old) * E_i)`. Normalize these weights stably in log space,
draw parent indices using an unbiased resampling rule,
copy the selected configurations into the next generation, and evolve them at
`β_new`. Repeat along the temperature schedule.

This is a **design**, not an implemented population operation. Resampling needs
independent copies even when a parent is selected more than once, independent
random streams for offspring, and a way to transfer configurations across MPI
ranks, including model caches. It must also update the target of every member
without retaining stale replica-exchange ladder state. Track ancestry when
estimating uncertainty: offspring sharing a parent are correlated. `Population`
provides the members and parallel execution, but currently has no
backend-independent resampling collective.

## API reference

### The population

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
merge_statistics!
distribute_logweight!
```

### Exchange and ladder

```@docs
exchange!
exchange_statistics
exchange_log_ratio
attempt_exchange_pair!
set_betas
group_samples
optimize_exchange_interval!
```
