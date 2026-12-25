"""
    log_sum(a, b)
    log_sum(values)

Add numbers given by their logarithms, ``\\ln(e^a + e^b) = \\max(a,b) + \\ln(1 + e^{-|a-b|})``,
which holds whichever is larger and never overflows. Sums spanning many orders of magnitude need
this, a partition sum above all. `-Inf + -Inf` is `-Inf` rather than `NaN`.

```julia
exp(log_sum(log(2.0), log(3.0)))   # 5.0
```
"""
@inline function log_sum(a::Real, b::Real)
    ap, bp = promote(a, b)
    ap == bp == -Inf && return ap # catch -Inf + -Inf = -Inf that would otherwise yield NaN
    return ap > bp ? ap + log1p(exp(bp - ap)) : bp + log1p(exp(ap - bp))
end

function log_sum(values::AbstractVector{<:Real})
    n = length(values)
    n > 0 || throw(ArgumentError("values must be non-empty"))
    acc = values[1]
    @inbounds for i in 2:n
        acc = log_sum(acc, values[i])
    end
    return acc
end

"""
    logistic(x::Real)

Numerically stable logistic sigmoid:

`σ(x) = 1 / (1 + exp(-x))`
"""
@inline function logistic(x::Real)
    if x ≥ 0
        return inv(1 + exp(-x))
    end
    ex = exp(x)
    return ex / (1 + ex)
end


#### Histogram indexing by coordinate ####

# `StatsBase.Histogram` indexes by bin number; these index by the coordinate itself, in any
# dimension. Reading a coordinate outside the histogram gives `missing`, writing one throws.
Base.getindex(h::AbstractHistogram{T,1}, x::Real) where {T} = getindex(h, (x,))
function Base.getindex(h::Histogram{T,N}, xs::NTuple{N,Real}) where {T,N}
    idx = StatsBase.binindex(h, xs)
    if checkbounds(Bool, h.weights, idx...)
        return @inbounds h.weights[idx...]
    else
        return missing
    end
end

Base.setindex!(h::AbstractHistogram{T,1}, value::Real, x::Real) where {T} =
    setindex!(h, value, (x,))
function Base.setindex!(h::Histogram{T,N}, value::Real, xs::NTuple{N,Real}) where {T,N}
    h.isdensity && error("Density histogram must have float-type weights")
    idx = StatsBase.binindex(h, xs)
    if checkbounds(Bool, h.weights, idx...)
        @inbounds h.weights[idx...] = value
    else
        throw(DomainError(idx,"the histogram is not defined for this value"))
    end
end



import StatsBase.kldivergence
"""
    kldivergence(P::Histogram, Q)

Kullback-Leibler divergence of a measured one-dimensional histogram from an analytic reference,
``\\sum_x P(x) \\ln[P(x)/Q(x)]``. `P.weights` are taken as probabilities, so normalize them first,
and `Q` is evaluated at each bin's **left edge**. Empty bins contribute nothing.
"""
function kldivergence(P::Histogram, Q::Function)
    kld = 0.0
    for (i, x) in enumerate(P.edges[1])
        if i <= length(P.weights)
            @inbounds p = P.weights[i]
            if p > 0
                q = Q(x)
                kld += p * log(p / q)
            end
        end
    end
    return kld
end

"""
    split_domain(bins, n, overlap) -> Vector

Split the domain `bins` into `n` contiguous pieces, consecutive pieces sharing `overlap` of
their width. The pieces cover all of `bins`, so they are a cover and not a partition.
Every part has the same width, the first starts at `bins[1]` and the last ends at `bins[end]`.

The width is a whole number of bins, rounded up, so the realised overlap is **at least**
`overlap` -- exactly it only when the bins divide evenly.

Indexing a range returns a range, so partitioning an energy spectrum yields ranges that a
binned log-weight takes directly — no bounds to snap, no grid to re-derive:

```julia
spectrum = (-2L^2):4:(2L^2)
wins = split_domain(spectrum, 4, 0.8)
window_weights = [WangLandauEnsemble(w; boundary = NegInfBoundary()) for w in wins]
```

`overlap = 0` gives pieces that merely touch. See [`domain`](@ref).
"""
function split_domain(bins::AbstractVector, n::Integer, overlap::Real)
    n >= 1 || throw(ArgumentError("need at least one piece, got n = $(n)"))
    0 <= overlap < 1 || throw(ArgumentError("overlap must lie in [0, 1), got $(overlap)"))
    m = length(bins)
    width = max(2, ceil(Int, m / (1 + (n - 1) * (1 - overlap))))
    width <= m || throw(ArgumentError(
        "$(n) pieces at overlap $(overlap) need $(width) of $(m) bins each"))
    stride = (m - width) / max(n - 1, 1)
    return [bins[clamp(round(Int, 1 + (k - 1) * stride), 1, m - width + 1) .+ (0:width - 1)]
            for k in 1:n]
end
