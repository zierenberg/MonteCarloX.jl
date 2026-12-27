const Topology = Union{AbstractVector{<:Integer}, SimpleGraph}

"""
    IsingSystem(topology; J=1, h=0)
    IsingSystem(J::SparseMatrixCSC; h=0, geometry=nothing)

Ising system −J Σ_{<ij>} σσ − h Σσ with σ = ±1. A sparse coupling matrix gives
−½ Σ_{ij} J_ij σσ instead (spin glasses, directed couplings).
"""
function IsingSystem(topo::Topology; J=1, h=0, kwargs...)
    prt = _init_partners(topo)
    pair = PairInteraction(J, prt)
    ints = iszero(h) ? (pair,) : (pair, ExternalField(h))
    return SpinSystem(Spin(1//2), ints, length(prt); geometry=_geometry(topo), kwargs...)
end

function IsingSystem(J::SparseMatrixCSC; h=0, kwargs...)
    pair = PairInteractionMatrix(J)
    ints = iszero(h) ? (pair,) : (pair, ExternalField(h))
    return SpinSystem(Spin(1//2), ints, size(J, 1); kwargs...)
end

"""
    BlumeCapelSystem(topology; J=1, D=0, h=0)
    BlumeCapelSystem(J::SparseMatrixCSC; D=0, h=0, geometry=nothing)

Blume–Capel system −J Σ_{<ij>} σσ + D Σσ² − h Σσ with σ ∈ {−1,0,+1}.
"""
function BlumeCapelSystem(topo::Topology; J=1, D=0, h=0, kwargs...)
    prt = _init_partners(topo)
    pair = PairInteraction(J, prt)
    ints = iszero(h) ? (pair, CrystalField(D)) : (pair, ExternalField(h), CrystalField(D))
    return SpinSystem(Spin(1), ints, length(prt); geometry=_geometry(topo), kwargs...)
end

function BlumeCapelSystem(J::SparseMatrixCSC; D=0, h=0, kwargs...)
    pair = PairInteractionMatrix(J)
    ints = iszero(h) ? (pair, CrystalField(D)) : (pair, ExternalField(h), CrystalField(D))
    return SpinSystem(Spin(1), ints, size(J, 1); kwargs...)
end

"""
    XYSystem(topology; J=1, h=0)

XY (planar rotor) system −J Σ_{<ij>} cos(θi−θj); a complex `h` is an in-plane field. The
rotation half-width is an update keyword: `spin_flip!(sys, sampler; Δθ)`.
"""
function XYSystem(topo::Topology; J=1, h=0, kwargs...)
    prt = _init_partners(topo)
    pair = PairInteraction(float(J), prt, Ref(0.0))
    ints = iszero(h) ? (pair,) : (pair, ExternalField(complex(float(h))))
    return SpinSystem(XYSpin(), ints, length(prt); geometry=_geometry(topo), kwargs...)
end

"""
    HeisenbergSystem(topology; J=1)

Classical Heisenberg system −J Σ_{<ij>} s⃗ᵢ·s⃗ⱼ with unit-vector spins.
"""
function HeisenbergSystem(topo::Topology; J=1, kwargs...)
    prt = _init_partners(topo)
    return SpinSystem(HeisenbergSpin(), (PairInteraction(float(J), prt, Ref(0.0)),),
                      length(prt); geometry=_geometry(topo), kwargs...)
end

"""
    VisionConeIsingSystem(dims; κ, J=1)

Nonreciprocal Ising system (Garcés–Levis): reciprocal coupling `J` to all lattice neighbors
plus the extra cone coupling `κ` forward. The pair term stays a proper Hamiltonian term — a
valid multicanonical coordinate — while the full `energy` throws.
"""
function VisionConeIsingSystem(dims::AbstractVector{<:Integer}; κ, J=1, kwargs...)
    d = Tuple(Int.(dims))
    ints = (PairInteraction(J, lattice_partners(d)), VisionConeInteraction(κ, d))
    return SpinSystem(Spin(1//2), ints, prod(d); geometry=d, kwargs...)
end

"""
    VisionConeBlumeCapelSystem(dims; κ, D=0, J=1)

Nonreciprocal Blume–Capel system; the pair and crystal-field terms stay Hamiltonian terms.
"""
function VisionConeBlumeCapelSystem(dims::AbstractVector{<:Integer}; κ, D=0, J=1, kwargs...)
    d = Tuple(Int.(dims))
    ints = (PairInteraction(J, lattice_partners(d)), VisionConeInteraction(κ, d),
            CrystalField(D))
    return SpinSystem(Spin(1), ints, prod(d); geometry=d, kwargs...)
end

"""
    EdwardsAndersonSystem(dims; rng, dist=:bimodal)

Edwards–Anderson spin glass on a periodic hypercubic lattice with quenched random bonds:
`dist=:bimodal` draws J_ij = ±1, `dist=:gaussian` draws J_ij ~ N(0,1).
"""
function EdwardsAndersonSystem(dims::AbstractVector{<:Integer}; rng, dist::Symbol=:bimodal,
                               kwargs...)
    draw = dist === :bimodal ? (r -> rand(r, (-1.0, 1.0))) :
           dist === :gaussian ? randn :
           throw(ArgumentError("dist must be :bimodal or :gaussian (got $dist)"))
    d = Tuple(Int.(dims))
    return IsingSystem(lattice_random_J(d, rng; dist=draw); geometry=d, kwargs...)
end

"""
    HopfieldSystem(patterns::AbstractMatrix{<:Integer})

Hopfield associative memory: Ising spins with J_ij = (1/N) Σ_μ ξ_i^μ ξ_j^μ from the pattern
matrix ξ (N×P, entries ±1). Experimental: interface and normalization may change.
"""
function HopfieldSystem(patterns::AbstractMatrix{<:Integer}; kwargs...)
    @warn "HopfieldSystem is experimental" maxlog=1
    return SpinSystem(Spin(1//2), (PairInteractionMatrix(hopfield_J(patterns)),),
                      size(patterns, 1); kwargs...)
end
