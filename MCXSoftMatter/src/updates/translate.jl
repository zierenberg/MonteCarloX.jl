function translate!(sys::ParticleSystem{D,T}, sampler::AbstractAcceptSampler, Δ::T; chain::Bool=false) where {D,T}
    if chain
        _translate_chain!(sys, sampler, Δ)
    else
        _translate_monomer!(sys, sampler, Δ)
    end
end

# Accept dispatch: the model hands the sampler physical quantities, never a logweight. A linear
# ensemble takes the O(1) local ΔE (accept!(sampler, dE), no energy(sys) call); a nonlinear ensemble
# takes the absolute energies around the move and drives record!. islinear(ens) is a
# compile-time constant, so the branch folds away and the linear path stays allocation-free.
@inline function _accept_delta!(sampler::AbstractAcceptSampler, sys, dE)
    if islinear(logweight(sampler))
        return accept!(sampler, dE)
    else
        E_old = energy(sys)
        return accept!(sampler, E_old => E_old + dE)
    end
end

#### Monomer translate ####

function _translate_monomer!(sys::ParticleSystem{D,T}, sampler::AbstractAcceptSampler, Δ::T) where {D,T}
    rng = sampler.rng
    idx = rand(rng, 1:length(sys.positions))

    displacement = SVector{D,T}(ntuple(_ -> Δ * (T(2) * rand(rng, T) - one(T)), Val(D)))
    new_pos = constrain(sys.env, sys.positions[idx] + displacement)

    dE = _monomer_energy_change(sys, idx, new_pos)
    if _accept_delta!(sampler, sys, _total_dE(dE))
        sys.positions[idx] = new_pos
        update_particle!(sys.cell_list, idx, new_pos)
        _update_cache!(sys.cache, dE)
    end
    return nothing
end

#### Chain translate ####

function _translate_chain!(sys::ParticleSystem{D,T,TEnv,P,<:Polymer}, sampler::AbstractAcceptSampler, Δ::T) where {D,T,TEnv,P}
    rng = sampler.rng
    n = rand(rng, 1:length(sys.molecules))
    mol = sys.molecules[n]
    M         = mol.length
    start_idx = mol.offset + 1

    displacement = SVector{D,T}(ntuple(_ -> Δ * (T(2) * rand(rng, T) - one(T)), Val(D)))

    dE = _pair_energy_change(sys, start_idx, M, displacement)
    if _accept_delta!(sampler, sys, dE)
        @inbounds for k in 1:M
            idx     = start_idx + k - 1
            new_pos = constrain(sys.env, sys.positions[idx] + displacement)
            sys.positions[idx] = new_pos
            update_particle!(sys.cell_list, idx, new_pos)
        end
        sys.cache.pair += dE
    end
    return nothing
end
