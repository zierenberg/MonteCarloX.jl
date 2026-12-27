"""
    MCXSpins

Spin systems for use with MonteCarloX.jl.

A system is a spin type (the local degree of freedom) plus a tuple of interaction terms:

    SpinSystem(Spin(1), (PairInteraction(J, partners), CrystalField(Δ)), N)

Spin types: `Spin(S)` (discrete, σ-convention), `XYSpin()`, `HeisenbergSpin()`.
Interactions: `PairInteraction` (uniform J, local neighborhood), `PairInteractionMatrix`
(sparse J_ij), `ExternalField`, `CrystalField`, `VisionConeInteraction` (nonreciprocal).
The classic models are one-liners; their topology argument is a dims vector (periodic
lattice), a `SimpleGraph`, or a sparse J_ij matrix:

    IsingSystem([L,L]; J=1, h=0)            BlumeCapelSystem([L,L]; J=1, D=0.5, h=0)
    IsingSystem(graph; J, h)                XYSystem([L,L]; J, h)
    IsingSystem(J_sparse; h)                HeisenbergSystem([L,L]; J)
    VisionConeIsingSystem([L,L]; κ)         VisionConeBlumeCapelSystem([L,L]; κ, D)
    HopfieldSystem(patterns)                EdwardsAndersonSystem(dims; rng, dist)

# Interface (required for `spin_flip!`)
    propose_state(rng, sys, i, params...)   new spin state
    delta_interactions(sys, i, s_new)       one delta per term (optional)
    modify!(sys, i, s_new, δs)              apply the change

# Updates
`spin_flip!` (Metropolis/Glauber/heat bath), `cluster_update!` (`Wolff`, `SwendsenWang`),
`spin_exchange!` (Kawasaki), and `SiteEvents(sys, NFoldRates(β=β))` under MonteCarloX's
`KineticSampler` for the n-fold way (rejection-free, continuous time).

# Observables
`energy`, `magnetization`, `structure_factor`, `correlation_length`
"""
module MCXSpins

using Random
using Graphs
using SparseArrays: SparseMatrixCSC, sparse
using LinearAlgebra: issymmetric, dot, diagind
using StaticArrays: SVector, StaticVector
using MonteCarloX: AbstractAcceptSampler,
                   AbstractSelectSampler,
                   BoltzmannEnsemble,
                   BinnedObject,
                   accept!,
                   select!,
                   GibbsSampler,
                   heat_bath_logweights,
                   logweight,
                   islinear,
                   AbstractEventHandlerRate,
                   EventRateTree,
                   BalanceFunction,
                   MetropolisBalance,
                   transition_rate,
                   assert_linear,
                   _as_logweight

import MonteCarloX
import MonteCarloX: total_rate, next_event
import MonteCarloX: logweight_terms, observable, observables

include("abstractions.jl")
export  AbstractSpinSystem,
        propose_state,
        init!,
        local_alternatives,
        delta_observable,
        modify!

include("systems/spin_types.jl")
export  SpinType,
        Spin,
        XYSpin,
        HeisenbergSpin,
        states

include("systems/geometries.jl")
export  lattice_random_J

include("interactions/interactions.jl")
include("interactions/pairwise.jl")
include("interactions/matrix.jl")
include("interactions/field.jl")
include("interactions/crystal_field.jl")
include("interactions/vision_cone.jl")
export  AbstractInteraction,
        PairInteraction,
        PairInteractionMatrix,
        ExternalField,
        CrystalField,
        VisionConeInteraction,
        SymmetricCoupling,
        AsymmetricCoupling,
        symmetry,
        partners

include("systems/spin_system.jl")
export  SpinSystem,
        observable_value,
        is_hamiltonian,
        geometry,
        energy,
        magnetization,
        delta_interactions

include("systems/models.jl")
export  IsingSystem,
        VisionConeIsingSystem,
        HopfieldSystem,
        EdwardsAndersonSystem,
        BlumeCapelSystem,
        VisionConeBlumeCapelSystem,
        XYSystem,
        HeisenbergSystem

include("observables/structure_factor.jl")
include("observables/correlation.jl")
export  structure_factor,
        correlation_length

include("updates/move_coordinates.jl")
include("updates/spin_flip.jl")
export  spin_flip!,
        HeatBathSampler,
        HeatBathConditional

include("updates/cluster_update.jl")
export  cluster_update!,
        Wolff,
        SwendsenWang,
        cluster_statistics

include("updates/spin_exchange.jl")
export  spin_exchange!

include("updates/site_events.jl")
export  SiteEvents,
        NFoldRates

include("exact_solutions/ising2d_exact.jl")
export  logdos_exact_ising2D

end # module MCXSpins
