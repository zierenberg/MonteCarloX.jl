module MonteCarloX

# Dependencies (declared once here; included files must not repeat `using`)
using Random
using StatsBase
import StatsBase: coef, islinear
using LinearAlgebra
using MPI
using Serialization
using RecipesBase

# Optional adapters used by specialized convenience components
include("system_adapters.jl")
export  nsites,
        local_state,
        local_alternatives,
        partners,
        delta_observable,
        modify!

include("infrastructure/binned_object.jl")
export  BinnedObject,
        AbstractBoundary,
        ErrorBoundary,
        NegInfBoundary,
        ZeroBoundary,
        centers,
        bin_edges,
        domain

include("logweights/abstract_logweight.jl")
export  AbstractLogWeight,
logweight,
islinear,
record!,
logweight_terms,
set_values!,
gain,
set_gain!

include("logweights/linear.jl")
export  LinearLogWeight

include("logweights/binned.jl")
export  BinnedLogWeight

include("logweights/function.jl")
export  FunctionLogWeight

include("logweights/composite.jl")
export  CompositeLogWeight

include("logweights/box.jl")
export  BoxLogWeight

include("logweights/protocols.jl")
include("logweights/adaptive.jl")
export  AdaptiveLogWeight,
        indomain,
        sampled,
        extend!,
        smooth!

include("ensembles/physics.jl")
export  BoltzmannEnsemble,
        MicrocanonicalEnsemble,
        GrandCanonicalEnsemble,
        MulticanonicalEnsemble,
        WangLandauEnsemble,
        SAMCEnsemble

include("samplers/abstract_sampler.jl")
export  AbstractSampler,
        steps,
        accepted,
        acceptance_rate

# ── Infrastructure ──────────────────────────────────────────────────────────

include("infrastructure/utils.jl")
export  split_domain

include("infrastructure/rng.jl")
export  MutableRandomNumbers,
        reset!

include("infrastructure/parallel_backends.jl")
export  ThreadsBackend,
        MPIBackend,
        init,
        finalize!,
        rank,
        is_root

include("populations/population.jl")
export  Population,
        distribute,
        members,
        samplers,
        systems,
        indices,
        on_root,
        with_parallel

include("infrastructure/checkpointing.jl")
export  CheckpointSession,
        init_checkpoint,
        checkpoint!,
        restore_checkpoint

include("infrastructure/monitoring.jl")
export  Roundtrips,
        flatness

# ── Measurements ────────────────────────────────────────────────────────────

include("infrastructure/measurements.jl")
export  Measurement,
        labels,
        Measurements,
        MeasurementSchedule,
        AlwaysSchedule,
        IntervalSchedule,
        TimedSchedule,
        times,
        data,
        measure!,
        is_complete

# ── Analysis ────────────────────────────────────────────────────────────────
#
# Post-hoc statistics of a recorded trace: how much independent information it holds, whether
# several chains agree, and what error bar the estimate carries. Distinct from the online
# monitors in `infrastructure/monitoring.jl`, which judge a run while it is still going.

include("analysis/samples.jl")
export  sort_samples,
        block_samples

include("analysis/autocorrelation.jl")
export  autocorrelation_time

include("analysis/convergence.jl")
export  rhat,
        ess

include("analysis/errors.jl")
export  blocking,
        jackknife,
        bootstrap

# ── Reweighting ─────────────────────────────────────────────────────────────

include("infrastructure/reweighting.jl")
export  ImportanceWeights,
        reweight,
        wham,
        log_normalization

# ── Event handlers (non-equilibrium) ────────────────────────────────────────

include("event_handler/abstract_event_handler.jl")
export  AbstractEventHandler,
        AbstractEventHandlerRate,
        AbstractEventHandlerTime,
        total_rate

include("event_handler/event_queue.jl")
export  EventQueue,
        set_time!

# ── Markov-chain Monte Carlo ────────────────────────────────────────────────

include("samplers/balance.jl")
export  BalanceFunction,
        MetropolisBalance,
        GlauberBalance,
        acceptance_probability,
        transition_rate

include("samplers/markov_chain.jl")
export  AbstractMarkovChainSampler

include("samplers/accept.jl")
export  AbstractAcceptSampler,
        AcceptSampler,
        MetropolisSampler,
        GlauberSampler,
        balance,
        accept!,
        accept_logratio!

include("samplers/select.jl")
export  AbstractSelectSampler,
        GibbsSampler,
        heat_bath_logweights,
        select!

include("populations/collectives.jl")
export  reduce_to_root!,
        broadcast_from_root!,
        gather_to_root,
        merge_statistics!,
        distribute_logweight!

include("populations/exchange.jl")
export  exchange!,
        exchange_statistics,
        optimize_exchange_interval!

include("infrastructure/step_size.jl")
export  AdaptiveStep,
        step_size,
        adapt!

# ── Kinetic Monte Carlo ─────────────────────────────────────────────────────

include("samplers/kinetic.jl")
export  AbstractKineticSampler,
        step!,
        next_time,
        next_event,
        observe!,
        advance!,
        KineticSampler,
        GillespieSampler

# Fenwick-tree rate handler: lives in event_handler/, included here so the KMC
# `total_rate`/`next_event` generics it overloads already exist.
include("event_handler/event_rate_tree.jl")
export  EventRateTree

# ── Independent sampling ───────────────────────────────────────────────────

include("samplers/independent.jl")
export  IndependentSampler,
        ImportanceSampling,
        RejectionSampling,
        sample!

end # module MonteCarloX
