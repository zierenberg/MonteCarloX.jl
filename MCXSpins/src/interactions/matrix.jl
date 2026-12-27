"""
    PairInteractionMatrix(J::SparseMatrixCSC)

Pair term with an arbitrary sparse coupling matrix: −½ Σ_{ij} J_ij ⟨s_i,s_j⟩, each bond counted
once (spin glasses, Hopfield). Column `i` holds the couplings acting on site `i`; the cache is
½Σ⟨s_i, w_i⟩ with w_i = Σ_j J_ji s_j.

Asymmetric `J` (directed couplings) is auto-detected: `energy` then throws and the cache is
deactivated, since updating it on a flip of `i` needs the Jᵀ column, which CSC cannot deliver
cheaply.
"""
struct PairInteractionMatrix{TJ<:Real, S} <: AbstractInteraction
    J::SparseMatrixCSC{TJ,Int}
    cache::Base.RefValue{Float64}
end
function PairInteractionMatrix(J::SparseMatrixCSC)
    return issymmetric(J) ? PairInteractionMatrix{eltype(J), SymmetricCoupling}(J, Ref(0.0)) :
                            PairInteractionMatrix{eltype(J), AsymmetricCoupling}(J, Ref(NaN))
end

symmetry(::PairInteractionMatrix{TJ,S}) where {TJ,S} = S()

@inline function partner_sum(J::SparseMatrixCSC, spins, i)
    acc = zero(eltype(J)) * zero(eltype(spins))
    @inbounds for ptr in J.colptr[i]:(J.colptr[i+1]-1)
        j = J.rowval[ptr]
        j != i && (acc += J.nzval[ptr] * spins[j])
    end
    return acc
end

@inline delta(t::PairInteractionMatrix, spins, i, s_new) =
    _dot(s_new - (@inbounds spins[i]), partner_sum(t.J, spins, i))
@inline energy(::PairInteractionMatrix, δ) = -δ
@inline commit!(::PairInteractionMatrix{TJ,AsymmetricCoupling}, δ) where TJ = nothing

energy(t::PairInteractionMatrix{TJ,SymmetricCoupling}) where TJ = -t.cache[]
energy(t::PairInteractionMatrix{TJ,AsymmetricCoupling}) where TJ =
    error("asymmetric J_ij: no Hamiltonian, cache deactivated")

function recompute!(t::PairInteractionMatrix{TJ,SymmetricCoupling}, spins) where TJ
    acc = 0.0
    @inbounds for i in eachindex(spins)
        acc += _dot(spins[i], partner_sum(t.J, spins, i))
    end
    t.cache[] = acc / 2
    return nothing
end
recompute!(t::PairInteractionMatrix{TJ,AsymmetricCoupling}, spins) where TJ = nothing

partners(t::PairInteractionMatrix, i) =
    Iterators.filter(!=(i), @view t.J.rowval[t.J.colptr[i]:(t.J.colptr[i+1]-1)])
observable(::PairInteractionMatrix) = :E_pair

@inline function delta(t::PairInteractionMatrix{TJ,SymmetricCoupling}, spins, ij::Tuple{Integer,Integer},
                       s_new::NTuple{2}) where TJ
    i, j = ij
    @inbounds dsi = s_new[1] - spins[i]
    @inbounds dsj = s_new[2] - spins[j]
    δ = _dot(dsi, partner_sum(t.J, spins, i)) + _dot(dsj, partner_sum(t.J, spins, j))
    Jij = zero(TJ)
    @inbounds for ptr in t.J.colptr[i]:(t.J.colptr[i+1]-1)
        t.J.rowval[ptr] == j && (Jij += t.J.nzval[ptr])
    end
    return δ + Jij * _dot(dsi, dsj)
end

delta(::PairInteractionMatrix{TJ,AsymmetricCoupling}, spins, ::Tuple{Integer,Integer}, ::NTuple{2}) where TJ =
    error("two-site exchange: asymmetric J_ij has no Hamiltonian")

function check_shape(t::PairInteractionMatrix, spintype, N)
    size(t.J, 1) == N || throw(ArgumentError(
        "coupling matrix is $(size(t.J, 1))×$(size(t.J, 2)) but the system has $N sites"))
    return nothing
end
