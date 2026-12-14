# MonteCarloX AI Summary (Read First)

Core concept: **MonteCarloX must stay concise, modular, and compact**.

- Concise: minimal public API surface, avoid feature duplication.
- Modular: clear separation between samplers, log-weights, measurements, and systems.
- Compact: prefer one general primitive over multiple special-case helpers.

MonteCarloX has three core concepts: targets, samplers, and populations. A target specifies what
is sampled, a sampler makes a draw or decision, and a population optionally coordinates several
targets and samplers. Together they specify a model-agnostic algorithm. A *simulation* binds
that algorithm to a user-defined system and executes the corresponding flow template.

## Architecture (current)

- Core abstractions: `AbstractSampler` and `AbstractLogWeight` (`src/samplers/`,
  `src/logweights/`). Systems remain model-owned; optional specialized adapters live in
  `src/system_adapters.jl`.
- Samplers split by primitive: `AbstractAcceptSampler` (`accept!`) with `MetropolisHastingsSampler`
  and its balance aliases `MetropolisSampler` / `GlauberSampler`; `AbstractSelectSampler`
  (`select!`) with `GibbsSampler`, `HeatBathSampler`, and `AbstractKineticSampler` /
  `Gillespie` nested inside it; `IndependentSampler` (importance or rejection mode) for
  independent draws.
- Targets are log-weight terms: `LinearLogWeight`, `BinnedLogWeight`, `BoxLogWeight`,
  `FunctionLogWeight`, `CompositeLogWeight`, plus `AdaptiveLogWeight` for flat-histogram
  learning. Physics names (`BoltzmannEnsemble`, `MulticanonicalEnsemble`, `WangLandauEnsemble`,
  `SAMCEnsemble`) are constructors over these, not separate types.
- `Population` coordinates members and collective operations (`exchange!`, `reduce_to_root!`);
  it is not a sampler.
- Measurement layer: `Measurement`, `Measurements`, schedules (`AlwaysSchedule`,
  `IntervalSchedule`, `TimedSchedule`) and `measure!` / `reset!`.
- Event-handler infrastructure for rate/time-based event queues.

## Key API patterns

- Acceptance logic is centralized through `accept!` and shared counters (`steps`, `accepted`, `acceptance_rate`).
- Histogram/tabulated generalized-ensemble methods use `AdaptiveLogWeight` with binned
  log-weight values; multicanonical reshapes them with `adapt!`, while Wang-Landau advances
  its gain through `adapt!` and exposes its state with `gain`.
- Multicanonical uses one compact general setter:
	- `set_logweight!(alg, range, f)` where `f` is evaluated on bin centers in the selected range.
	- Use this primitive for analytic reference initialization and boundary-tail shaping.

## Testing status and scope

- Tests are organized by module under `test/` and run from `test/runtests.jl`.
- Current multicanonical-focused tests pass, including the range/function `set_logweight!` behavior.

## Implementation principle

- New API design should default to the smallest general interface.
- If a proposal can be expressed by composing existing primitives, do not add new top-level API.
- Keep framework code free of model-specific assumptions.

## Guidance for contributors and agents

- Do not add model-specific logic to core framework code.
- When adding features, first look for a smaller general API instead of multiple task-specific entry points.
- Keep examples/notebooks aligned with exported APIs to avoid duplicated ad-hoc logic.
