module MonteCarloX

# Dependencies (declared once here; included files must not repeat `using`)
using Random
using StatsBase
import StatsBase: coef
using LinearAlgebra
using MPI
using Serialization
using RecipesBase

# Core abstractions (shared by all algorithms)
include("abstract_system.jl")
export  AbstractSystem,
        init!,
        nsites,
        local_state,
        local_states,
        local_alternatives,
        partners,
        delta_observable,
        modify!

include("infrastructure/binned_object.jl")
export  BinnedObject,
        DiscreteBinning,
        ContinuousBinning,
        ArbitraryContinuousBinning,
        AbstractBoundary,
        ErrorBoundary,
        NegInfBoundary,
        ZeroBoundary,
        get_centers,
        get_edges,
        get_values,
        set!

include("logweights/abstractions.jl")
include("logweights/linear.jl")
include("logweights/binned.jl")
include("logweights/function.jl")
include("logweights/composite.jl")
include("logweights/box.jl")
include("logweights/statistics.jl")
include("logweights/protocols.jl")
include("logweights/adaptive.jl")
export  AbstractLogWeight,
        LinearLogWeight,
        BinnedLogWeight,
        FunctionLogWeight,
        CompositeLogWeight,
        BoxLogWeight,
        AdaptiveLogWeight,
        VisitHistogram,
        Multicanonical,
        WangLandau,
        SAMC,
        statistics,
        protocol,
        d_logweight,
        log_cumweight,
        merge_statistics!,
        visited_range,
        extend!,
        smooth!,
        logweight,
        obsname,
        observables,
        islinear,
        records,
        record!,
        terms,
        table,
        coef,
        validate,
        set_logweight!,
        update_logweight!,
        modification_factor,
        set_modification_factor!

include("ensembles/physics.jl")
export  BoltzmannEnsemble,
        MicrocanonicalEnsemble,
        GrandCanonicalEnsemble,
        MulticanonicalEnsemble,
        WangLandauEnsemble,
        SAMCEnsemble,
        update!

include("algorithms/abstract_algorithm.jl")
export  AbstractAlgorithm,
        steps,
        accepted,
        acceptance_rate

# ── Infrastructure ──────────────────────────────────────────────────────────

include("infrastructure/utils.jl")
export  log_sum,
        binary_search,
        kldivergence,
        split_support,
        support

include("infrastructure/rng.jl")
export  MutableRandomNumbers,
        reset!

include("infrastructure/parallel_backends.jl")
export  ThreadsBackend,
        MPIBackend,
        init,
        finalize!,
        rank,
        size,
        is_root

include("populations/population.jl")
export  Population,
        distribute,
        members,
        algorithms,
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

include("measurements/measurements.jl")
include("measurements/autocorrelations.jl")
include("measurements/diagnostics.jl")
export  Measurement,
        labels,
        Measurements,
        MeasurementSchedule,
        AlwaysSchedule,
        IntervalSchedule,
        TimedSchedule,
        integrated_autocorrelation_time,
        integrated_autocorrelation_times, #TODO: this needs to be solved in PT
        tau_int,
        rhat,
        times,
        data,
        measure!,
        reset!,
        is_complete

# ── Ensembles ───────────────────────────────────────────────────────────────

# ── Reweighting ─────────────────────────────────────────────────────────────

include("infrastructure/reweighting.jl")
export  ImportanceWeights,
        reweight,
    wham,
        log_normalization,
        ess

# ── Event handlers (non-equilibrium) ────────────────────────────────────────

include("event_handler/abstractions.jl")
export  AbstractEventHandlerRate,
        AbstractEventHandlerTime

include("event_handler/list_event_rate_simple.jl")
export  ListEventRateSimple

include("event_handler/list_event_rate_active_mask.jl")
export  ListEventRateActiveMask

include("event_handler/event_queue.jl")
export  EventQueue,
        get_time,
        set_time!,
        add!

# ── Markov-chain Monte Carlo ────────────────────────────────────────────────

include("algorithms/balance.jl")
export  BalanceFunction,
        MetropolisBalance,
        GlauberBalance,
        acceptance_probability,
        transition_rate

include("algorithms/markov_chain_monte_carlo.jl")
export  AbstractMarkovChainMonteCarlo,
        reset!

include("algorithms/accept.jl")
export  AbstractAcceptAlgorithm,
        MetropolisHastingsAlgorithm,
        MetropolisAlgorithm,
        GlauberAlgorithm,
        balance,
        accept!,
        accept_logratio!

include("algorithms/select.jl")
export  AbstractSelectAlgorithm,
        GibbsAlgorithm,
        HeatBathConditional,
        HeatBathAlgorithm,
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
        exchange_log_ratio,
        attempt_exchange_pair!

include("populations/ladder.jl")
export  set_betas,
        group_samples,
        optimize_exchange_interval!

include("infrastructure/step_size.jl")
export  AdaptiveStep,
        step_size,
        adapt!

# ── Kinetic Monte Carlo ─────────────────────────────────────────────────────

include("algorithms/kinetic_monte_carlo.jl")
export  AbstractKineticMonteCarlo,
        next,
        step!,
        next_time,
        next_event,
        total_rate,
        event_source,
        observe!,
        advance!,
        Gillespie

# Fenwick-tree rate handler: lives in event_handler/, included here so the KMC
# `total_rate`/`next_event` generics it overloads already exist.
include("event_handler/event_rate_tree.jl")
export  EventRateTree

# Event generator family: sources that maintain their own rate ledger from a model
# interface. SiteEvents covers local-transition dynamics (n-fold way, contact processes);
# NFoldRates is the balance-induced rate rule (rejection-free Metropolis/Glauber).
include("event_handler/site_events.jl")
export  SiteEvents,
        NFoldRates

include("event_handler/reaction_events.jl")
export  ReactionEvents,
        nreactions

# ── Independent sampling ───────────────────────────────────────────────────

include("algorithms/sample.jl")
export  AbstractSampling,
        DirectSampling,
        ImportanceSampling,
        sample!,
        RejectionSampling

end # module MonteCarloX
