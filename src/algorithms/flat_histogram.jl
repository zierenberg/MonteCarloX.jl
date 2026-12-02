#### Parallel flat-histogram collectives ####
#
# Independent walkers that share one weight function: pool what they recorded on the root,
# refine there, broadcast back. The adaptation itself is in the log-weight
# (src/logweights/adaptive.jl); only the collectives live here.

"""
    ParallelMulticanonical(backend, alg)

Create `ParallelChains` for multicanonical algorithms.
Validates that the algorithm(s) carry an [`AdaptiveLogWeight`](@ref).
"""
function ParallelMulticanonical(backend::ThreadsBackend,
                                alg::AbstractVector{<:MetropolisHastingsAlgorithm{<:AdaptiveLogWeight}})
    return ParallelChains(backend, alg)
end

function ParallelMulticanonical(backend::MPIBackend,
                                alg::MetropolisHastingsAlgorithm{<:AdaptiveLogWeight})
    return ParallelChains(backend, alg)
end

"""
    merge_histograms!(pc)

Sum histograms across all chains into the root chain. After this call only the
root holds the merged histogram; other chains' buffers are unchanged.
Use `distribute_logweight!` to propagate the refined weights back.
"""
function merge_histograms!(pc::ParallelChains{ThreadsBackend, <:Vector{<:MetropolisHastingsAlgorithm{<:AdaptiveLogWeight}}})
    n = size(pc)
    r = root_chain(pc)
    h_root = get_values(histogram(algorithm(pc, r)))
    for i in 1:n
        i == r && continue
        h_root .+= get_values(histogram(algorithm(pc, i)))
    end
    return nothing
end

function merge_histograms!(pc::ParallelChains{<:MPIBackend, <:MetropolisHastingsAlgorithm{<:AdaptiveLogWeight}})
    MPI.Reduce!(get_values(histogram(algorithm(pc))), +, pc.backend.comm; root=pc.backend.root)
    return nothing
end

"""
    distribute_logweight!(pc)

Broadcast logweights from the root chain to all other chains.
"""
function distribute_logweight!(pc::ParallelChains{ThreadsBackend, <:Vector{<:MetropolisHastingsAlgorithm{<:AdaptiveLogWeight}}})
    r = root_chain(pc)
    root_lw = get_values(logweight(algorithm(pc, r)))
    n = size(pc)
    for i in 1:n
        i == r && continue
        get_values(logweight(algorithm(pc, i))) .= root_lw
    end
    return nothing
end

function distribute_logweight!(pc::ParallelChains{<:MPIBackend, <:MetropolisHastingsAlgorithm{<:AdaptiveLogWeight}})
    MPI.Bcast!(get_values(logweight(algorithm(pc))), pc.backend.root, pc.backend.comm)
    return nothing
end
