"""
    MCXSpins

Spin systems for use with MonteCarloX.jl.

A system is a spin type (local degree of freedom) plus a tuple of interaction terms:

    SpinSystem(Spin(1), (PairInteraction(J, partners), CrystalField(Δ)))

Spin types: `Spin(S)` (discrete, σ-convention), `XYSpin()`, `HeisenbergSpin()`.
Interactions: `PairInteraction` (uniform J, local neighborhood), `PairInteractionMatrix`
(sparse J_ij), `ExternalField`, `CrystalField`, `VisionConeInteraction` (nonreciprocal).
The classic models are one-liners; the topology argument is a dims vector (periodic
lattice), a `SimpleGraph`, or a sparse J_ij matrix:

    IsingSystem([L,L]; J=1, h=0)            BlumeCapelSystem([L,L]; J=1, D=0.5, h=0)
    IsingSystem(graph; J, h)                XYSystem([L,L]; J, h)
    IsingSystem(J_sparse; h)                HeisenbergSystem([L,L]; J)
    VisionConeIsingSystem([L,L]; κ)         VisionConeBlumeCapelSystem([L,L]; κ, D)
    HopfieldSystem(patterns)                EdwardsAndersonSystem(dims; rng, dist)

# Interface (required for spin_flip!)
    propose_state(rng, sys, i, params...) -> new spin state
    delta_interactions(sys, i, s_new)   -> one delta per term (optional)
    modify!(sys, i, s_new, δs)          -> apply change

# Updates
`spin_flip!` (Metropolis/Glauber/heat bath), `cluster_update!` (`Wolff`, `SwendsenWang` schemes),
`spin_exchange!` (Kawasaki), and `SiteEvents(sys, NFoldRates(β=β))` under MonteCarloX's
`KineticSampler` for the n-fold way (rejection-free, continuous time).

# Observables
`energy`, `magnetization`, `structure_factor`, `correlation_length`
"""
module MCXSpins

using Random
using Graphs
using SparseArrays: SparseMatrixCSC, sparse
using LinearAlgebra: issymmetric, dot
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
                   logistic,
                   AbstractEventHandlerRate,
                   EventRateTree,
                   BalanceFunction,
                   MetropolisBalance,
                   transition_rate,
                   delta_observable,
                   _as_logweight

import MonteCarloX
import MonteCarloX: modify!, partners, local_alternatives, nsites
import MonteCarloX: total_rate, next_event
import MonteCarloX: logweight_terms, observable, observables
using MonteCarloX: assert_linear

# -- Abstractions ---------------------------------------------------------------

include("abstractions.jl")
export  AbstractSpinSystem,
        pick_site,
        propose_state,
        init!

# -- Systems: spin types, geometries, SpinSystem, models -------------------------

include("systems/spin_types.jl")
export  SpinType,
        Spin,
        XYSpin,
        HeisenbergSpin,
        states

include("systems/geometries.jl")
export  lattice_random_J

# -- Interactions -----------------------------------------------------------------

include("interactions/interactions.jl")      # protocol: delta/commit!/energy + tuple walkers
include("interactions/pairwise.jl")          # PairInteraction (uniform J, local neighborhood)
include("interactions/matrix.jl")            # PairInteractionMatrix (sparse J_ij)
include("interactions/field.jl")             # ExternalField (uniform / site-dependent h)
include("interactions/crystal_field.jl")     # CrystalField (+Δ Σσ²)
include("interactions/vision_cone.jl")       # VisionConeInteraction (nonreciprocal)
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

# -- The composed system and the model one-liners ---------------------------------

include("systems/spin_system.jl")
export  SpinSystem,
        is_hamiltonian,
        geometry,
        energy,
        magnetization,
        delta_interactions

include("systems/ising.jl")
include("systems/blume_capel.jl")
include("systems/xy.jl")
include("systems/heisenberg.jl")
export  IsingSystem,
        VisionConeIsingSystem,
        HopfieldSystem,
        EdwardsAndersonSystem,
        BlumeCapelSystem,
        VisionConeBlumeCapelSystem,
        XYSystem,
        HeisenbergSystem

# -- Observables -------------------------------------------------------------------

include("observables/structure_factor.jl")
include("observables/correlation.jl")
export  structure_factor,
        correlation_length

# -- Updates -------------------------------------------------------------------------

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

# The n-fold way (Bortz-Kalos-Lebowitz): rejection-free local-transition dynamics. It holds a
# system, so it belongs with the models rather than in MonteCarloX's event sources -- see the
# file header. MonteCarloX contributes `EventRateTree` and `transition_rate`.
include("updates/site_events.jl")
export  SiteEvents,
        NFoldRates

# -- Exact results ---------------------------------------------------------------------

include("exact_solutions/ising2d_exact.jl")
export  logdos_exact_ising2D

end # module MCXSpins
