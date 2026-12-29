"""
    resample!(pop, logweights; replicate = deepcopy) -> ΔlogZ

Replace the population by `size(pop)` members drawn from it with probability proportional to
`exp.(logweights)`, and return `logsumexp(logweights) - log(size(pop))` -- the free-energy
increment of this step.

`logweights` is this rank's **local** part, one per [`members`](@ref), as
[`gather_to_root`](@ref) takes it. **Collective**: every rank must call it.

Only the systems move, and a selected one may be drawn several times. The samplers stay where
they are, so duplicated members keep their own distinct RNG streams and diverge from the next
sweep onwards -- which is what makes the duplicates independent again. `replicate` builds each
copy; the default `deepcopy` is correct for any system, and a type with a cheap `copy` should
pass it instead.

The return value is the reason to resample rather than exchange: `exp(logweights)` is normalized
away here, so the caller cannot recover it afterwards. Summed over a schedule it is
`log(Z(β_end)/Z(β_start))`.

```julia
logZ = log(Z₀)
for k in 1:(length(βs) - 1)
    Δβ = βs[k + 1] - βs[k]
    logZ += resample!(pop, [-Δβ * energy(sys) for sys in systems(pop)])
    with_parallel(pop) do _, sys, sampler
        sampler.logweight = BoltzmannEnsemble(β = βs[k + 1])
        sweep!(sys, sampler, n_sweeps)
    end
end
```
"""
function resample!(pop::Population{ThreadsBackend}, logweights::AbstractVector{<:Real};
                   replicate = deepcopy)
    _check_resample(pop, logweights)
    delta_logZ, src = _resample_plan(logweights, rand(first(pop.samplers).rng))
    previous = copy(pop.systems)
    @inbounds for j in eachindex(pop.systems)
        pop.systems[j] = replicate(previous[src[j]])
    end
    return delta_logZ
end

function resample!(pop::Population{<:MPIBackend}, logweights::AbstractVector{<:Real};
                   replicate = deepcopy)
    _check_resample(pop, logweights)
    comm, root = pop.backend.comm, pop.backend.root

    gathered_logw = Vector{Float64}(undef, size(pop))
    MPI.Allgatherv!(collect(Float64, logweights),
                    MPI.VBuffer(gathered_logw, diff(pop.member_bounds)), comm)
    u = MPI.bcast(is_root(pop) ? rand(first(pop.samplers).rng) : 0.0, comm; root = root)
    delta_logZ, src = _resample_plan(gathered_logw, u)

    chunks = MPI.gather(pop.systems, comm; root = root)
    selected = MPI.bcast(is_root(pop) ? let all_systems = reduce(vcat, chunks)
                             [replicate(all_systems[s]) for s in src]
                         end : nothing, comm; root = root)

    @inbounds for (k, i) in enumerate(members(pop))
        pop.systems[k] = selected[i]
    end
    return delta_logZ
end

function _offspring(weights::AbstractVector{<:Real}, u::Real)
    R = length(weights)
    total = sum(weights)
    src = Vector{Int}(undef, R)
    cumulative, filled, last_positive = 0.0, 0, 1
    @inbounds for i in 1:R
        weights[i] > 0 && (last_positive = i)
        cumulative += weights[i] / total
        upto = min(R, floor(Int, R * cumulative + u))
        for j in (filled + 1):upto
            src[j] = i
        end
        filled = max(filled, upto)
    end
    # Rounding can leave the last cumulative a hair below 1; those slots belong to the last
    # member that carried any weight.
    @inbounds for j in (filled + 1):R
        src[j] = last_positive
    end
    return src
end

# Shifting by the maximum keeps exp() in range; the shift comes back in the free energy.
function _resample_plan(logweights::AbstractVector{<:Real}, u::Real)
    peak = maximum(logweights)
    isfinite(peak) || throw(ArgumentError(
        "every resampling weight is $(peak); the population carries no weight at all"))
    weights = exp.(logweights .- peak)
    delta_logZ = peak + log(sum(weights)) - log(length(logweights))
    return delta_logZ, _offspring(weights, u)
end

function _check_resample(pop::Population, logweights::AbstractVector)
    pop.systems === nothing && throw(ArgumentError(
        "resample! replaces systems, but this population has none"))
    length(logweights) == length(pop.samplers) || throw(ArgumentError(
        "got $(length(logweights)) weights for $(length(pop.samplers)) local members; " *
        "pass this rank's part, one per `members(pop)`"))
    return nothing
end