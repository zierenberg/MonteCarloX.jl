using Test
using Random
using MonteCarloX
using MCXSpins
using StaticArrays: SVector
import Graphs

test_lattice_J(dims, rng; directed=false) = lattice_random_J(Tuple(dims), rng; directed=directed)

run_flips!(sys, sampler, n) = (for _ in 1:n; spin_flip!(sys, sampler); end)

"Energy of the symmetric terms only — what is defined for a system whose total energy is not."
symmetric_energy(sys) = sum(MCXSpins.energy(t) for t in sys.interactions
                            if MCXSpins.symmetry(t) isa MCXSpins.SymmetricCoupling)

"Cache exactness: the O(1) caches against a fresh O(N) recompute."
function cache_drift(sys)
    cached(s) = MCXSpins.is_hamiltonian(s) ? energy(s) : symmetric_energy(s)
    E_cached = cached(sys)
    MCXSpins.recompute_all!(sys)
    return abs(E_cached - cached(sys))
end

"The energy walk against recomputed energy differences over random accepted moves."
function finite_diff_dev(sys, rng, nmoves, prop_args...)
    dev = 0.0
    for _ in 1:nmoves
        i = rand(rng, 1:length(sys.spins))
        s_new = propose_state(rng, sys, i, prop_args...)
        d = delta_observable(sys, Val(:E), i, s_new)
        E0 = energy(sys; full=true)
        modify!(sys, i, s_new)
        E1 = energy(sys; full=true)
        dev = max(dev, abs(E1 - E0 - d))
    end
    return dev
end

"Exact ⟨e⟩/site of an L×L Ising at β by enumeration; `M` restricts to the Σσ == M sector."
function exact_ising_avg_e(L, β; M=nothing)
    partners = MCXSpins.lattice_partners((L, L))
    N = L * L
    Es = Float64[]
    for c in 0:(2^N - 1)
        m = 0
        E = 0
        for i in 1:N
            σi = ((c >> (i - 1)) & 1) == 1 ? 1 : -1
            m += σi
            for j in partners[i]
                j > i || continue
                E -= σi * (((c >> (j - 1)) & 1) == 1 ? 1 : -1)
            end
        end
        (M === nothing || m == M) && push!(Es, E)
    end
    w = exp.(-β .* (Es .- minimum(Es)))
    return sum(Es .* w) / sum(w) / N
end

@testset "MCXSpins" begin
    include("test_systems.jl")
    include("test_updates.jl")
    include("test_observables.jl")
    include("test_performance_contract.jl")
end
