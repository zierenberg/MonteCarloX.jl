#### Ladder helpers ####
#
# Building and tuning the parameter schedule a population samples over.

"""
    group_samples(samples, n) -> Vector{Vector{Float64}}

Sort a trace into one vector per ladder index. Dispatches on the sample format:
- `AbstractVector{<:AbstractVector{<:Real}}`: already grouped by index, returned as-is.
- `AbstractVector{<:Tuple{<:Integer,<:Real}}`: flat `(index, value)` tuples sorted into bins.

The flat form is what a member records while the ladder permutes under it -- push
`(indices(pop)[i], value)` each measurement, [`gather_to_root`](@ref) the traces, group them here.
"""
group_samples(samples::AbstractVector{<:AbstractVector{<:Real}}, n::Integer) = samples

function group_samples(samples::AbstractVector{<:Tuple{<:Integer,<:Real}}, n::Integer)
    grouped = [Float64[] for _ in 1:n]
    for (idx, e) in samples
        1 <= idx <= n || throw(ArgumentError("sample index $idx out of bounds for $n ladders"))
        push!(grouped[idx], float(e))
    end
    return grouped
end

"""
    group_samples(labels, values, n) -> Vector{Vector{Float64}}

Columnar form: `labels[k]` says which of the `n` sources `values[k]` came from. Nested input,
one entry per member as [`gather_to_root`](@ref) returns it, is flattened first.
"""
function group_samples(labels::AbstractVector{<:Integer}, values::AbstractVector{<:Real},
                       n::Integer)
    length(labels) == length(values) || throw(DimensionMismatch(
        "got $(length(labels)) labels for $(length(values)) values"))
    grouped = [Float64[] for _ in 1:n]
    for (idx, v) in zip(labels, values)
        1 <= idx <= n || throw(ArgumentError("sample label $idx out of bounds for $n sources"))
        push!(grouped[idx], float(v))
    end
    return grouped
end

"""
    group_samples(labels, values) -> Dict

As above for a label that names its source rather than numbering it — a `Symbol`, say.
"""
function group_samples(labels::AbstractVector, values::AbstractVector{<:Real})
    length(labels) == length(values) || throw(DimensionMismatch(
        "got $(length(labels)) labels for $(length(values)) values"))
    grouped = Dict{eltype(labels),Vector{Float64}}()
    for (key, v) in zip(labels, values)
        push!(get!(() -> Float64[], grouped, key), float(v))
    end
    return grouped
end

function group_samples(labels::AbstractVector{<:AbstractVector},
                       values::AbstractVector{<:AbstractVector{<:Real}})
    length(labels) == length(values) || throw(DimensionMismatch(
        "got $(length(labels)) label traces for $(length(values)) value traces"))
    grouped = Dict{eltype(eltype(labels)),Vector{Float64}}()
    for (ls, vs) in zip(labels, values)
        for (key, part) in group_samples(ls, vs)
            append!(get!(() -> Float64[], grouped, key), part)
        end
    end
    return grouped
end

function group_samples(labels::AbstractVector{<:AbstractVector{<:Integer}},
                       values::AbstractVector{<:AbstractVector{<:Real}}, n::Integer)
    length(labels) == length(values) || throw(DimensionMismatch(
        "got $(length(labels)) label traces for $(length(values)) value traces"))
    grouped = [Float64[] for _ in 1:n]
    for (ls, vs) in zip(labels, values)
        for (g, part) in enumerate(group_samples(ls, vs, n))
            append!(grouped[g], part)
        end
    end
    return grouped
end

"""
    optimize_exchange_interval!(pt, local_samples, sweeps_after_exchange; ...)

Adapt post-exchange local sweep counts from integrated autocorrelation times of
energy traces per ladder index.

`local_samples` can be either:
- `AbstractVector{<:AbstractVector{<:Real}}`: pre-grouped traces per ladder index.
- `AbstractVector{<:Tuple{<:Integer,<:Real}}`: flat `(ladder_index, value)` tuples.

Returns the tuned interval for each locally owned member.
"""
function optimize_exchange_interval!(pop::Population,
                                     local_samples,
                                     sweeps_after_exchange::AbstractVector{<:Integer};
                                     base_sweeps::Integer,
                                     min_sweeps::Integer=1,
                                     max_sweeps::Integer=typemax(Int),
                                     min_points::Integer=400,
                                     max_lag::Union{Nothing,Integer}=200)
    n = size(pop)
    length(sweeps_after_exchange) == n || throw(ArgumentError("sweeps_after_exchange must have length size(pop)"))

    if pop isa Population{<:MPIBackend}
        comm = pop.backend.comm
        root = pop.backend.root
        all_samples = MPI.gather(local_samples, comm; root=root)

        if is_root(pop)
            merged = [Float64[] for _ in 1:n]
            for rank_samples in all_samples
                grouped = group_samples(rank_samples, n)
                for i in 1:n
                    append!(merged[i], grouped[i])
                end
            end
            taus = integrated_autocorrelation_times(merged; min_points=min_points, max_lag=max_lag)
            _retune_exchange_sweeps!(sweeps_after_exchange, taus, base_sweeps, min_sweeps, max_sweeps)
        end

        MPI.Bcast!(sweeps_after_exchange, root, comm)
        return _local_intervals(pop, sweeps_after_exchange)
    end

    grouped = group_samples(local_samples, n)
    taus = integrated_autocorrelation_times(grouped; min_points=min_points, max_lag=max_lag)
    _retune_exchange_sweeps!(sweeps_after_exchange, taus, base_sweeps, min_sweeps, max_sweeps)
    return _local_intervals(pop, sweeps_after_exchange)
end

# The tuned interval of each locally owned member, read at its current ladder position.
_local_intervals(pop::Population, sweeps_after_exchange) =
    [sweeps_after_exchange[indices(pop)[i]] for i in members(pop)]

function _retune_exchange_sweeps!(sweeps_after_exchange::AbstractVector{<:Integer},
                                  taus::AbstractVector{<:Real},
                                  base_sweeps::Integer,
                                  min_sweeps::Integer,
                                  max_sweeps::Integer)
    finite_taus = filter(isfinite, taus)
    tau_ref = isempty(finite_taus) ? 1.0 : median(finite_taus)

    @inbounds for i in eachindex(sweeps_after_exchange)
        scale = isfinite(taus[i]) ? taus[i] / tau_ref : 1.0
        target = round(Int, base_sweeps * scale)
        sweeps_after_exchange[i] = clamp(target, min_sweeps, max_sweeps)
    end
    return sweeps_after_exchange
end

"""
    set_betas(n, βmin, βmax, mode; T=Float64)

Create a beta ladder of length `n` between `βmin` and `βmax`.

Modes:
- `:uniform`: linearly spaced from `βmax` to `βmin`.
- `:geometric`: geometrically spaced from `βmax` to `βmin`.
"""
function set_betas(nreplicas::Integer,
                   βmin::Real,
                   βmax::Real,
                   mode::Symbol;
                   T::Type{<:Real}=Float64)
    nreplicas >= 2 || throw(ArgumentError("nreplicas must be >= 2"))

    vals = if mode == :uniform
        range(float(βmax), float(βmin), length=Int(nreplicas))
    elseif mode == :geometric
        exp.(range(log(float(βmax)), log(float(βmin)), length=Int(nreplicas)))
    else
        throw(ArgumentError("unknown beta mode $(mode); use :uniform or :geometric"))
    end

    return Vector{T}(vals)
end
