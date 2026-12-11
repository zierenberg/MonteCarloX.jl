# Build Your Own System

MonteCarloX provides **samplers**, not complete simulations.
Your job is to define the **system state** and **local update rules**.
The framework handles acceptance, event scheduling, and sampling infrastructure.

## Minimal requirements

To use MonteCarloX samplers, you need:

1. **System state type** — your model's configuration
2. **Local update function** — proposes changes and uses `accept!` or `step!`
3. **Quantities needed by the sampler** — energy difference, event rates, etc.

You do *not* need to implement the full framework.
Start simple and add advanced features incrementally.

---

## Discrete-state sampling (Metropolis, Glauber, HeatBath)

### Core pattern

```julia
using MonteCarloX

# 1. Define system state
mutable struct MySystem
    # state variables
end

# 2. Compute energy (or log-weight)
energy(sys::MySystem, i) = # ... compute (local) total energy

# 3. Local update proposes change and uses accept!
function update!(sys::MySystem, sampler::AbstractAcceptSampler; delta=0.1)
    i = rand(sampler.rng, 1:length(sys))
    # backup old state
    tmp = sys[i]
    energy_old = energy(sys, i)
    # local change
    sys[i] += delta * (2 * rand(sampler.rng) - 1)
    energy_new = energy(sys, i)
    if !accept!(sampler, energy_old => energy_new)
        sys[i] = tmp
    end
end

# 4. Run the simulation
sampler = MetropolisSampler(Xoshiro(42), BoltzmannEnsemble(β = 1.0))
sys = MySystem(...)
for step in 1:10_000
    update!(sys, sampler)
end
```

### Checklist
- Define your system state type.
- Define the total energy (or log-weight) function.
- In your update function: propose → compute energies → `accept!(sampler, E_old => E_new)` → apply if accepted / revert if rejected (or `accept!(sampler, ΔE)` when the target is linear).
- Pass the RNG from `sampler.rng` to random operations.

---

## Continuous-time sampling (Gillespie)

### Core pattern

```julia
using MonteCarloX

mutable struct MyProcess <: AbstractSystem
    # state variables
end

# 1. Provide event rates (must return a vector)
function MonteCarloX.event_source(sys::MyProcess, t)
    # compute rates for each possible event
    return [rate1, rate2, ...]
end

# 2. Apply event (modify state in-place)
function MonteCarloX.modify!(sys::MyProcess, event::Int, t)
    # modify state based on event index
    if event == 1
        # birth event
    elseif event == 2
        # death event
    end
    return nothing
end

# 3. Run with step! or advance!
sampler = Gillespie(Xoshiro(42))
sys = MyProcess(...)
T = 100.0

# Manual loop
for _ in 1:10_000
    t, event = step!(sampler, event_source(sys, time(sampler)))
    event === nothing && break
    modify!(sys, event, t)
end

# Or use advance! with callbacks
advance!(sampler, sys, T;
    rates=(state, t) -> event_source(state, t),
    update!=(state, event, t) -> modify!(state, event, t),
)
```

### Checklist
- Define state type (subtype `AbstractSystem`).
- Implement `event_source(state, t)` returning event rate vector.
- Implement `modify!(state, event, t)` to apply state changes.
- Use `step!` for manual control or `advance!` for callback-based integration.

---

## Measuring observables

`Measurements` is an optional helper for scheduling observations:

```julia
using MonteCarloX

# Define what to measure and when
# The second argument is either:
#   - An interval (e.g., 1:10 means measure every 10 steps)
#   - A vector of specific times/steps (e.g., collect(0:10:100) for steps 0,10,20,...)
measurements = Measurements([
    :energy => (sys -> energy(sys)) => Float64[],
    :magnetization => (sys -> magnetization(sys)) => Float64[],
], interval=10)

# At each measurement opportunity:
measure!(measurements, sys, step_index)

# Access results:
energy_data = measurements[:energy].data
```

You can measure manually with vectors if you prefer — `Measurements` just adds convenience.

---

## Key points

- **Samplers are model-agnostic**: the same `MetropolisSampler` works for spin systems, Bayesian posteriors, or custom models.
- **State management is yours**: MonteCarloX never modifies your system directly; updates happen in your code or mediated by other packages (cf. MCXSpins).
- **RNG is passed from the sampler**: always use `sampler.rng` for randomness.
- **Checkpointing**: serialize (e.g. `sys` and `sampler`) for restart capability.
- **Parallel extensions build on the same interface**: a `Population` of your systems, with `exchange!` or `merge_statistics!` on top.

See the `MCXSpins` package as example for system implementations.

## API reference

The system protocol a sampler may ask for. A model implements the subset its updates need.

```@docs
AbstractSystem
init!
nsites
local_state
local_states
local_alternatives
partners
delta_observable
modify!
```
