#### What an adaptive log-weight records ####
#
# Separated from the weight itself because the methods differ only in what they accumulate: a
# visit histogram (multicanonical, Wang-Landau, SAMC), a transition matrix (TMMC), a deposited
# bias (metadynamics).

abstract type AbstractStatistics end

function Base.:(==)(a::T, b::T) where {T<:AbstractStatistics}
    all(getfield(a, f) == getfield(b, f) for f in fieldnames(T))
end

"""
    VisitHistogram(bins)

Visit counts over `bins`, plus the cumulative record of which bins have ever been reached and
the range actually visited. `reset!` clears the counts; the cumulative parts describe the whole
run and survive it.
"""
mutable struct VisitHistogram{BO<:BinnedObject} <: AbstractStatistics
    counts :: BO
    ever   :: BitVector
    min    :: Float64
    max    :: Float64
end

VisitHistogram(counts::BinnedObject) = VisitHistogram(counts, get_values(counts) .> 0, Inf, -Inf)
VisitHistogram(bins) = VisitHistogram(BinnedObject(bins, 0.0))

@inline histogram(s::VisitHistogram) = s.counts
@inline visited(s::VisitHistogram) = s.ever

"""
    visited_range(s) -> (x_min, x_max)

Cumulative range reached across all iterations; `(Inf, -Inf)` before the first visit.
"""
@inline visited_range(s::VisitHistogram) = (s.min, s.max)

# Hot path: counts and the range only. The `ever` mask is folded in at the iteration
# boundaries (`mark_visited!`), which is where it is read.
@inline function record!(s::VisitHistogram, x)
    s.counts[x] += 1
    xf = Float64(x)
    xf < s.min && (s.min = xf)
    xf > s.max && (s.max = xf)
    return nothing
end

@inline function mark_visited!(s::VisitHistogram)
    s.ever .|= get_values(s.counts) .> 0
    return nothing
end

function reset!(s::VisitHistogram)
    mark_visited!(s)
    h = get_values(s.counts)
    fill!(h, zero(eltype(h)))
    return nothing
end

"""
    merge_statistics!(dst, src)

Pool what `src` recorded into `dst` — counts here, transition counts or deposited bias for the
schemes that record those. The collective that moves statistics between walkers is separate
(`reduce_to_root!`).
"""
function merge_statistics!(dst::VisitHistogram, src::VisitHistogram)
    get_values(dst.counts) .+= get_values(src.counts)
    dst.ever .|= src.ever
    dst.min = min(dst.min, src.min)
    dst.max = max(dst.max, src.max)
    return dst
end
