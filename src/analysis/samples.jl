"""
    sort_samples(obs::Measurements, observable[, n]) -> Vector{Vector{Float64}}
    sort_samples(traces[, n])                        -> Vector{Vector{Float64}}
    sort_samples(obs, observable), sort_samples(traces) -> Dict

Sort a labelled trace into one trace per source. Both input shapes keep each label with its
value: a [`Measurements`](@ref) read for one `observable`, one or one per member; or
`(labels, values)` pairs, one per member.

Integer labels are positions and sort dense -- `n` entries, empty where a source produced
nothing. Without `n` it is the largest label seen, which cannot see trailing empty sources, so
pass it where the schedule length is known. Any other label type sorts into a `Dict`.

```julia
sort_samples(obs, :E, size(pop))
sort_samples(gather_to_root(pop, [(labels(o), data(o, :E)) for o in obs]), size(pop))
```
"""
function sort_samples end

_traces(obs::Measurements, observable::Symbol) = [(labels(obs), data(obs, observable))]
_traces(obs::AbstractVector{<:Measurements}, observable::Symbol) =
    [(labels(o), data(o, observable)) for o in obs]

const PairedTraces  = AbstractVector{<:Tuple{AbstractVector,AbstractVector}}
const IndexedTraces = AbstractVector{<:Tuple{AbstractVector{<:Integer},AbstractVector}}

# The largest position reached by any trace; an empty one contributes none.
_nsources(traces::IndexedTraces) =
    maximum((maximum(ls; init = 0) for (ls, _) in traces); init = 0)

sort_samples(obs::Union{Measurements,AbstractVector{<:Measurements}}, observable::Symbol,
             n::Integer) = sort_samples(_traces(obs, observable), n)

sort_samples(obs::Union{Measurements,AbstractVector{<:Measurements}}, observable::Symbol) =
    sort_samples(_traces(obs, observable))

function sort_samples(traces::PairedTraces, n::Integer)
    sorted = [Float64[] for _ in 1:n]
    for (ls, vs) in traces
        _check_trace(ls, vs)
        for (idx, v) in zip(ls, vs)
            1 <= idx <= n || throw(ArgumentError("sample label $idx out of bounds for $n sources"))
            push!(sorted[idx], float(v))
        end
    end
    return sorted
end

sort_samples(traces::IndexedTraces) = sort_samples(traces, _nsources(traces))

function sort_samples(traces::PairedTraces)
    K = isempty(traces) ? Any : mapreduce(t -> eltype(first(t)), promote_type, traces)
    sorted = Dict{K,Vector{Float64}}()
    for (ls, vs) in traces
        _check_trace(ls, vs)
        for (key, v) in zip(ls, vs)
            push!(get!(() -> Float64[], sorted, key), float(v))
        end
    end
    return sorted
end

@inline _check_trace(ls, vs) = length(ls) == length(vs) || throw(DimensionMismatch(
    "got $(length(ls)) labels for $(length(vs)) values"))

"""
    block_samples(samples, blocksize) -> Vector{<:SubArray}

Cut a trace into contiguous blocks of `blocksize` samples, as views:

```julia
bs = block_samples(E, 16 * ceil(Int, autocorrelation_time(E)))
blocking(bs); jackknife(f, bs); bootstrap(f, rng, bs)
```

Blocking is what makes the units independent, so the blocks must be long compared to the
[`autocorrelation_time`](@ref) — ``\\gtrsim 10\\,\\tau_\\mathrm{int}``, with at least ~20 of
them. Shorter, and every estimator built on them understates the error.

A partial block is **dropped** off the **front**: equal weighting needs equal lengths, and the
oldest samples are the ones still carrying thermalization bias.

See [`sort_samples`](@ref) for the by-label sibling, whose blocks are unequal in length.
"""
function block_samples(samples::AbstractVector, blocksize::Integer)
    blocksize >= 1 || throw(ArgumentError("blocksize must be >= 1, got $blocksize"))
    g = length(samples) ÷ blocksize
    g >= 2 || throw(ArgumentError(
        "blocksize = $(blocksize) leaves $g blocks of $(length(samples)) samples; need at least 2"))
    start = lastindex(samples) - g * blocksize + 1        # back-aligned: drop the oldest samples
    return [view(samples, (start + (j - 1) * blocksize):(start + j * blocksize - 1)) for j in 1:g]
end
