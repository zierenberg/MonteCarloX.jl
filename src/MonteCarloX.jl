module MonteCarloX

using Random
using StatsBase
import StatsBase: coef, islinear
using LinearAlgebra
using MPI
using Serialization
using RecipesBase

include("infrastructure/binned_object.jl")
export  BinnedObject,
        AbstractBoundary,
        ErrorBoundary,
        NegInfBoundary,
        ZeroBoundary,
        centers,
        bin_edges,
        domain,
        set_values!

include("logweights/abstract_logweight.jl")
export  AbstractLogWeight,
        logweight,
        logweight_terms,
        islinear,
        record!,
        adapt!,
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

include("logweights/adaptive.jl")
export  AdaptiveLogWeight,
        indomain,
        sampled,
        extend!,
        smooth!,
        reset!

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

include("infrastructure/utils.jl")
export  split_domain

include("infrastructure/rng.jl")
export  MutableRandomNumbers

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
        resample!,
        with_parallel

include("infrastructure/checkpointing.jl")
export  CheckpointSession,
        init_checkpoint,
        checkpoint!,
        restore_checkpoint

include("infrastructure/monitoring.jl")
export  Roundtrips,
        flatness

include("infrastructure/measurements.jl")
export  Measurement,
        Measurements,
        MeasurementSchedule,
        AlwaysSchedule,
        IntervalSchedule,
        TimedSchedule,
        labels,
        times,
        data,
        measure!,
        is_complete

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

include("infrastructure/reweighting.jl")
export  ImportanceWeights,
        reweight,
        wham,
        log_normalization

include("event_handler/abstract_event_handler.jl")
export  AbstractEventHandler,
        AbstractEventHandlerRate,
        AbstractEventHandlerTime,
        total_rate

include("event_handler/event_queue.jl")
export  EventQueue,
        set_time!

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
include("populations/resample.jl")
export  exchange!,
        exchange_statistics,
        optimize_exchange_interval!

include("infrastructure/step_size.jl")
export  AdaptiveStep,
        step_size

include("samplers/kinetic.jl")
export  AbstractKineticSampler,
        step!,
        next_time,
        next_event,
        observe!,
        advance!,
        KineticSampler,
        GillespieSampler

include("event_handler/event_rate_tree.jl")
export  EventRateTree

include("samplers/independent.jl")
export  IndependentSampler,
        ImportanceSampling,
        RejectionSampling,
        sample!

end
