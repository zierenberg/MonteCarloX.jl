# binned log weights for discrete and continuous variables
# (designed for histogram-based methods like multicanonical sampling and Wang-Landau)
abstract type AbstractBin end
import Base: ==

#### Boundary behavior ####

"""
    AbstractBoundary

What a [`BinnedObject`](@ref) does when it is read or written outside its domain:
[`ErrorBoundary`](@ref), [`NegInfBoundary`](@ref) or [`ZeroBoundary`](@ref). The choice is part
of the object, not of the call site, so a weight that must forbid the outside and a histogram
that may ignore it cannot be confused.
"""
abstract type AbstractBoundary end

"""
    ErrorBoundary()

Out-of-domain access throws a `BoundsError`. The default, and the right choice for a
Wang-Landau table whose bins the walker must not leave unnoticed.
"""
struct ErrorBoundary   <: AbstractBoundary end

"""
    NegInfBoundary()

Out-of-domain reads return `-Inf`, writes are ignored: a log-weight that forbids everything
outside its bins. This is what makes a binned log-weight a hard window.
"""
struct NegInfBoundary  <: AbstractBoundary end

"""
    ZeroBoundary()

Out-of-domain reads return `zero(T)`, writes are ignored: a histogram that simply does not
count what falls outside.
"""
struct ZeroBoundary    <: AbstractBoundary end

@inline _oob_value(::ErrorBoundary,  ::Type{T}) where T = throw(BoundsError())
@inline _oob_value(::NegInfBoundary, ::Type{T}) where T = T(-Inf)
@inline _oob_value(::ZeroBoundary,   ::Type{T}) where T = zero(T)

@inline _oob_setindex!(::ErrorBoundary)    = throw(BoundsError())
@inline _oob_setindex!(::AbstractBoundary) = nothing  # no-op for permissive boundaries


### Bin types

"""
    DiscreteBinning(start, step, num)

Binning of a discrete coordinate: `num` grid points at `start + step * (0:num-1)`, each its
own bin. Bin centres are exactly the attainable values, so an Ising energy or a particle
number is represented without rounding.
"""
struct DiscreteBinning{T<:Real} <: AbstractBin
    start :: T
    step  :: T
    num   :: Int
end

"""
    ContinuousBinning(start, step, num)

Uniform binning of a continuous coordinate: `num` bins with edges `start + step * (0:num)`,
bin `i` covering `[edge_i, edge_{i+1})`. Lookup is `O(1)` arithmetic.
"""
struct ContinuousBinning{T<:Real} <: AbstractBin
    start :: T   # first edge
    step  :: T   # bin width
    num   :: Int  # number of bins
end

"""
    ArbitraryContinuousBinning(edges, centers)

Non-uniform binning of a continuous coordinate, bin `i` covering `[edges[i], edges[i+1])`.
Lookup is a binary search, `O(log n)`. A [`ContinuousBinning`](@ref) promotes to this form when
bins of unequal width are needed -- a coarse bulk and a finely resolved tail, say.
"""
struct ArbitraryContinuousBinning{T<:Real} <: AbstractBin
    edges   :: Vector{T}
    centers :: Vector{T}
end

# promote uniform → arbitrary
function ArbitraryContinuousBinning(b::ContinuousBinning{T}) where T
    edges = collect(range(b.start, step=b.step, length=b.num+1))
    bin_centers = collect(range(b.start + b.step/2, step=b.step, length=b.num))
    return ArbitraryContinuousBinning(edges, bin_centers)
end


#### Unchecked bin index ####

@inline function _binindex(bins::NTuple{N,B}, xs::NTuple{N,Real}) where {N,B<:AbstractBin}
    ntuple(i -> _binindex(bins[i], xs[i]), N)
end
@inline _binindices(bins::NTuple{N,B}, xs::Vararg{Real,N}) where {N,B<:AbstractBin} = _binindex(bins, xs)

# DiscreteBinning
@inline function _binindex(b::DiscreteBinning, x)
    @inbounds Int(round((x - b.start) / b.step)) + 1
end
# special case for integer
@inline function _binindex(b::DiscreteBinning{T}, x::T) where T<:Integer
    div(x - b.start, b.step) + 1
end

# ContinuousBinning (uniform) — O(1)
# clamp before floor() to avoid InexactError when x is far out of range
@inline function _binindex(b::ContinuousBinning, x::Real)
    raw = (x - b.start) / b.step
    clamped = clamp(raw, -1.0, b.num + 1.0)
    floor(Int, clamped) + 1
end

# ArbitraryContinuousBinning — O(log n)
@inline function _binindex(b::ArbitraryContinuousBinning, x::Real)
    searchsortedlast(b.edges, x)
end


#### Bounds checking ####

@inline _nbins(b::DiscreteBinning) = b.num
@inline _nbins(b::ContinuousBinning) = b.num
@inline _nbins(b::ArbitraryContinuousBinning) = length(b.centers)

@inline _is_inbounds(b::AbstractBin, idx::Int) = 1 <= idx <= _nbins(b)

@inline function _checked_binindex(b::AbstractBin, x)
    idx = _binindex(b, x)
    _is_inbounds(b, idx) ? idx : nothing
end

@inline function _checked_binindices(bins::NTuple{N,B}, xs::NTuple{N,Real}) where {N,B<:AbstractBin}
    idxs = ntuple(i -> _binindex(bins[i], xs[i]), Val(N))
    oob = ntuple(i -> _is_inbounds(bins[i], idxs[i]), Val(N))
    all(oob) || return nothing
    return idxs
end


#### Bin accessors ####

# DiscreteBinning
@inline centers(b::DiscreteBinning) = collect(b.start:b.step:b.start + b.step*(b.num-1))
@inline bin_edges(b::DiscreteBinning) = collect(b.start - b.step/2 : b.step : b.start + b.step*(b.num-1) + b.step/2)
@inline domain(b::DiscreteBinning) = range(b.start, step=b.step, length=b.num)
==(a::DiscreteBinning, b::DiscreteBinning) = (a.start == b.start && a.step == b.step && a.num == b.num)

# ContinuousBinning (uniform)
@inline centers(b::ContinuousBinning) = collect(range(b.start + b.step/2, step=b.step, length=b.num))
@inline bin_edges(b::ContinuousBinning) = collect(range(b.start, step=b.step, length=b.num+1))
@inline domain(b::ContinuousBinning) = range(b.start + b.step/2, step=b.step, length=b.num)
==(a::ContinuousBinning, b::ContinuousBinning) = (a.start == b.start && a.step == b.step && a.num == b.num)

# ArbitraryContinuousBinning
@inline centers(b::ArbitraryContinuousBinning) = b.centers
@inline bin_edges(b::ArbitraryContinuousBinning) = b.edges
@inline domain(b::ArbitraryContinuousBinning) = b.centers
==(a::ArbitraryContinuousBinning, b::ArbitraryContinuousBinning) = (a.edges == b.edges && a.centers == b.centers)


#### Factory functions ####

@inline function _discrete_binning_from_domain(d::AbstractRange{T}) where {T<:Real}
    return DiscreteBinning(first(d), T(step(d)), length(d))
end

@inline function _discrete_binning_from_domain(d::AbstractVector{T}) where {T<:Real}
    n = length(d)
    n >= 2 || throw(ArgumentError("Cannot create bins from a single value."))
    steps = diff(d)
    all(steps .== steps[1]) ||
        throw(ArgumentError("Non-equidistant discrete bins not supported without ExplicitBinning."))
    return DiscreteBinning(d[1], steps[1], n)
end

@inline function _continuous_binning_from_domain(d::AbstractRange{T}) where {T<:Real}
    length(d) >= 2 || throw(ArgumentError("Continuous bin edges must contain at least two values."))
    s  = T <: Integer ? Float64(first(d)) : first(d)
    st = T <: Integer ? Float64(step(d))  : step(d)
    return ContinuousBinning(s, st, length(d) - 1)
end

@inline function _continuous_binning_from_domain(d::AbstractVector{T}) where {T<:Real}
    length(d) >= 2 || throw(ArgumentError("Continuous bin edges must contain at least two values."))
    if eltype(d) <: Integer
        d = float.(d)
    end
    edges = collect(d)
    steps = diff(edges)
    # uniform spacing → ContinuousBinning (O(1)), otherwise ArbitraryContinuousBinning (O(log n))
    if all(s -> isapprox(s, steps[1]), steps)
        return ContinuousBinning(edges[1], steps[1], length(edges) - 1)
    else
        bin_centers = @inbounds (edges[1:end-1] .+ edges[2:end]) .* 0.5
        return ArbitraryContinuousBinning(edges, bin_centers)
    end
end

@inline function _bin_from_domain(d::Union{AbstractRange{T},AbstractVector{T}}, interpretation::Symbol) where {T<:Real}
    if interpretation === :auto
        return eltype(d) <: Integer ? _discrete_binning_from_domain(d) : _continuous_binning_from_domain(d)
    elseif interpretation === :discrete
        return _discrete_binning_from_domain(d)
    elseif interpretation === :continuous
        return _continuous_binning_from_domain(d)
    else
        throw(ArgumentError("Invalid interpretation=$(interpretation). Use :auto, :discrete, or :continuous."))
    end
end


#### BinnedObject ####

"""
    BinnedObject(domain, init; boundary=ErrorBoundary(), interpretation=:auto)

Construct a binned object for the given domain and initial value.

The `boundary` keyword controls out-of-bounds access:
- `ErrorBoundary()` (default): throw `BoundsError`
- `NegInfBoundary()`: return `-Inf` (useful for log-weights)
- `ZeroBoundary()`: return `zero(T)` (useful for histograms)

# Examples
```julia
# Discrete 1D
bo1d = BinnedObject(0:10, 0.0)
# Discrete ND
bo2d = BinnedObject((0:5, 0:5), 0.0)
# Continuous 1D (uniform edges → O(1) lookup)
bo1d_cont = BinnedObject(0.0:0.5:5.0, 0.0)
# Continuous ND
bo2d_cont = BinnedObject((0.0:0.5:5.0, 0.0:0.5:5.0), 0.0)
# Log-weight that returns -Inf outside domain
lw = BinnedObject(0:10, 0.0; boundary=NegInfBoundary())
```
"""
struct BinnedObject{N,T<:Real,B<:AbstractBin,Bnd<:AbstractBoundary}
    bins :: NTuple{N,B}
    values :: Array{T,N}
end

function BinnedObject(domain::AbstractRange{T}, init::S; boundary::AbstractBoundary=ErrorBoundary(), interpretation::Symbol=:auto) where {T<:Real, S}
    return BinnedObject((domain,), init; boundary=boundary, interpretation=interpretation)
end

function BinnedObject(domain::AbstractVector{T}, init::S; boundary::AbstractBoundary=ErrorBoundary(), interpretation::Symbol=:auto) where {T<:Real, S}
    return BinnedObject((domain,), init; boundary=boundary, interpretation=interpretation)
end

function BinnedObject(
    domains::NTuple{N,Union{AbstractRange{T},AbstractVector{T}}},
    init::Real;
    boundary::AbstractBoundary=ErrorBoundary(),
    interpretation::Symbol=:auto,
) where {N,T<:Real}
    bins = ntuple(i -> _bin_from_domain(domains[i], interpretation), N)
    # Check all bins are of the same type
    @assert all(map(b -> typeof(b) == typeof(bins[1]), bins)) "All bins must be of the same type for NTuple type stability."
    sizes = ntuple(i -> _nbins(bins[i]), N)
    values = fill(init, sizes...)
    return BinnedObject{N,typeof(init),typeof(bins[1]),typeof(boundary)}(bins, values)
end
# catch for invalid domain types
function BinnedObject(domain, init)
    throw(ArgumentError("Invalid domain type for BinnedObject: Expected AbstractRange or AbstractVector of Real numbers, or a tuple of such (**but with identical types**)."))
end
# default constructor
@inline BinnedObject(domain; boundary::AbstractBoundary=ErrorBoundary(), interpretation::Symbol=:auto) = BinnedObject(domain, 0.0; boundary=boundary, interpretation=interpretation)

# size of the values array
@inline Base.size(lw::BinnedObject) = size(lw.values)

"""
    centers(bo::BinnedObject, dim::Int)
    centers(bo::BinnedObject{1})
    centers(bo::BinnedObject{N})

Return bin centers along one dimension. With no dimension, a 1D object returns its center
vector directly; an N-dimensional object returns an N-tuple of per-dimension center vectors.
For discrete bins the centers are exactly the attainable values.
"""
@inline centers(bo::BinnedObject, dim::Int) = centers(bo.bins[dim])
@inline centers(bo::BinnedObject{1}) = centers(bo, 1)
@inline centers(bo::BinnedObject{N}) where {N} = ntuple(dim -> centers(bo, dim), Val(N))

"""
    values(bo::BinnedObject)

Return the underlying array of bin values.
"""
@inline Base.values(bo::BinnedObject) = bo.values

"""
    domain(bo::BinnedObject, dim::Int)
    domain(bo::BinnedObject{1})
    domain(bo::BinnedObject{N})

Coordinate domain represented by the bin centres. Uniform dimensions return a range; arbitrary
continuous dimensions return their stored center vector. N-D objects return a tuple containing
one coordinate domain per axis.
"""
@inline domain(bo::BinnedObject, dim::Int) = domain(bo.bins[dim])
@inline domain(bo::BinnedObject{1}) = domain(bo, 1)
@inline domain(bo::BinnedObject{N}) where {N} = ntuple(dim -> domain(bo, dim), Val(N))

"""
    bin_edges(bo::BinnedObject, dim::Int)
    bin_edges(bo::BinnedObject{1})
    bin_edges(bo::BinnedObject{N})

Return bin edges along one dimension. With no dimension, a 1D object returns its edge vector
directly; an N-dimensional object returns an N-tuple of per-dimension edge vectors. For
discrete bins these are the boundaries halfway between attainable values.
"""
@inline bin_edges(bo::BinnedObject, dim::Int) = bin_edges(bo.bins[dim])
@inline bin_edges(bo::BinnedObject{1}) = bin_edges(bo, 1)
@inline bin_edges(bo::BinnedObject{N}) where {N} = ntuple(dim -> bin_edges(bo, dim), Val(N))

"""
    bin_edges(h::StatsBase.Histogram, dim::Int)
    bin_edges(h::StatsBase.Histogram{<:Any,1})
    bin_edges(h::StatsBase.Histogram{<:Any,N})

Bin edges of a `StatsBase.Histogram`, under the same convention as the `BinnedObject` methods
above. StatsBase names this notion `edges` too, but only as a struct field, so there is no
generic of theirs to extend -- these methods make the accessor uniform across both.
"""
@inline bin_edges(h::Histogram, dim::Int) = h.edges[dim]
@inline bin_edges(h::Histogram{<:Any,1}) = h.edges[1]
@inline bin_edges(h::Histogram{<:Any,N}) where {N} = h.edges

# access via lw() syntax
@inline function (lw::BinnedObject{1,T,B,Bnd})(x::Real) where {T,B,Bnd}
    idx = _checked_binindex(lw.bins[1], x)
    idx === nothing && return _oob_value(Bnd(), T)
    return @inbounds lw.values[idx]
end
@inline function (lw::BinnedObject{N,T,B,Bnd})(xs::Vararg{Real,N}) where {N,T,B,Bnd}
    idxs = _checked_binindices(lw.bins, xs)
    idxs === nothing && return _oob_value(Bnd(), T)
    return @inbounds lw.values[idxs...]
end

# access via lw[] syntax
@inline function Base.getindex(lw::BinnedObject{1,T,B,Bnd}, x::Real) where {T,B,Bnd}
    idx = _checked_binindex(lw.bins[1], x)
    idx === nothing && return _oob_value(Bnd(), T)
    return @inbounds lw.values[idx]
end
@inline function Base.getindex(lw::BinnedObject{N,T,B,Bnd}, xs::Vararg{Real,N}) where {N,T,B,Bnd}
    idxs = _checked_binindices(lw.bins, xs)
    idxs === nothing && return _oob_value(Bnd(), T)
    return @inbounds lw.values[idxs...]
end
@inline function Base.setindex!(lw::BinnedObject{1,T,B,Bnd}, v, x::Real) where {T,B,Bnd}
    idx = _checked_binindex(lw.bins[1], x)
    if idx === nothing
        _oob_setindex!(Bnd())
        return v
    end
    return @inbounds (lw.values[idx] = v)
end
@inline function Base.setindex!(lw::BinnedObject{N,T,B,Bnd}, v, xs::Vararg{Real,N}) where {N,T,B,Bnd}
    idxs = _checked_binindices(lw.bins, xs)
    if idxs === nothing
        _oob_setindex!(Bnd())
        return v
    end
    return @inbounds (lw.values[idxs...] = v)
end

@inline function _update_bin!(f::F, bo::BinnedObject{1,T,B,Bnd}, x::Real) where {F,T,B,Bnd}
    idx = _checked_binindex(bo.bins[1], x)
    if idx === nothing
        _oob_setindex!(Bnd())
        return nothing
    end
    return @inbounds (bo.values[idx] = f(bo.values[idx]))
end

@inline function _update_bin!(f::F, bo::BinnedObject{N,T,B,Bnd},
                              xs::Vararg{Real,N}) where {F,N,T,B,Bnd}
    idxs = _checked_binindices(bo.bins, xs)
    if idxs === nothing
        _oob_setindex!(Bnd())
        return nothing
    end
    return @inbounds (bo.values[idxs...] = f(bo.values[idxs...]))
end

"""
    push!(bo::BinnedObject, x)

Record a sample at coordinate `x` by incrementing its bin (a histogram `push!`). This lets a
`BinnedObject` histogram serve directly as a [`Measurement`](@ref) data container. Out-of-range
samples follow the object's boundary policy (silently ignored under the default `ZeroBoundary`).
For an `N`-dimensional object pass the coordinates as a tuple.
"""
@inline Base.push!(bo::BinnedObject{1,T}, x::Real) where {T} =
    (_update_bin!(v -> v + one(T), bo, x); bo)
@inline Base.push!(bo::BinnedObject{N,T}, xs::NTuple{N,Real}) where {N,T} =
    (_update_bin!(v -> v + one(T), bo, xs...); bo)

"""
    empty!(bo::BinnedObject)

Zero all bin values in place, preserving the binning. Lets `reset!(::Measurement)` clear a
histogram-backed measurement between runs.
"""
@inline Base.empty!(bo::BinnedObject) = (fill!(bo.values, zero(eltype(bo.values))); bo)

"""
    fit(BinnedObject, samples, bins) -> BinnedObject

Count `samples` into `bins`, as `fit(Histogram, data, edges)` does for a `StatsBase.Histogram`.
Samples outside `bins` are dropped, so the counts are what the binning covers and nothing else.

```julia
hists = [fit(BinnedObject, group, E_bins) for group in sort_samples(obs, :E, n)]
```
"""
function StatsBase.fit(::Type{BinnedObject}, samples, bins;
                       boundary::AbstractBoundary = ZeroBoundary())
    bo = BinnedObject(bins, 0; boundary = boundary)
    for x in samples
        push!(bo, x)
    end
    return bo
end

"""
    mergewith!(op, a::BinnedObject, bs::BinnedObject...)

Combine the bin values of `bs` into `a` with `op`, leaving the sources untouched:
`mergewith!(+, h1, h2)` pools two histograms, `mergewith!(|, m1, m2)` unions two masks. All
objects must span the same domain.
"""
function Base.mergewith!(op, a::BinnedObject, bs::BinnedObject...)
    for b in bs
        _assert_same_domain(a, b)
        values(a) .= op.(values(a), values(b))
    end
    return a
end

"""
    similar(bo::BinnedObject, ::Type{S})

A zeroed object over the same bins and boundary, with element type `S` -- a `Bool` mask beside
a counting histogram, say.
"""
@inline Base.similar(bo::BinnedObject{N,T,B,Bnd}, ::Type{S}) where {N,T,B,Bnd,S<:Real} =
    BinnedObject{N,S,B,Bnd}(bo.bins, fill(zero(S), size(bo.values)))

# BinnedObject equality
==(a::BinnedObject, b::BinnedObject) = (a.values == b.values && a.bins == b.bins)

"""
    zero(lw::BinnedObject)

Return a new `BinnedObject` of the same bins and boundary as `lw` but with all values set to zero.
"""
function Base.zero(lw::BinnedObject{N,T,B,Bnd}) where {N,T,B,Bnd}
    new_values = fill(zero(T), size(lw.values))
    return BinnedObject{N,T,B,Bnd}(lw.bins, new_values)
end

# helper to check if two BinnedObject objects have the same binning structure
@inline function _assert_same_domain(lw1::BinnedObject, lw2::BinnedObject)
    @assert length(lw1.bins) == length(lw2.bins) "BinnedObject objects must have the same number of dimensions."
    for i in 1:length(lw1.bins)
        b1, b2 = lw1.bins[i], lw2.bins[i]
        @assert typeof(b1) == typeof(b2) "Bin types must match in each dimension."
        if b1 isa DiscreteBinning
            @assert b1.start == b2.start "Discrete bins must have the same start."
            @assert b1.step == b2.step "Discrete bins must have the same step."
            @assert b1.num == b2.num "Discrete bins must have the same num."
        end
        if b1 isa ContinuousBinning
            @assert b1.start == b2.start "Continuous bins must have the same start."
            @assert b1.step == b2.step "Continuous bins must have the same step."
            @assert b1.num == b2.num "Continuous bins must have the same num."
        end
        if b1 isa ArbitraryContinuousBinning
            @assert b1.edges == b2.edges "Arbitrary continuous bins must have the same edges."
        end
    end
    return nothing
end


function set_values!(
    bo::BinnedObject,
    xrange::Union{Tuple{<:Real,<:Real},AbstractRange{<:Real}},
    f::Function,
)
    length(size(bo.values)) == 1 ||
        throw(ArgumentError("`set!` currently supports only 1D binned log-weights"))

    cs = centers(bo, 1)
    n = length(cs)

    xleft, xright = if xrange isa Tuple
        Float64(min(xrange[1], xrange[2])), Float64(max(xrange[1], xrange[2]))
    else
        Float64(min(first(xrange), last(xrange))), Float64(max(first(xrange), last(xrange)))
    end

    idx_left = clamp(searchsortedfirst(cs, xleft), 1, n)
    idx_right = clamp(searchsortedlast(cs, xright), 1, n)
    idx_left <= idx_right ||
        throw(ArgumentError("selected range does not overlap any bin centers"))

    if cs[idx_left] > xright || cs[idx_right] < xleft
        throw(ArgumentError("selected range does not overlap any bin centers"))
    end

    @inbounds for i in idx_left:idx_right
        x = cs[i]
        bo.values[i] = Float64(f(x))
    end

    return nothing
end
@inline set_values!(bo::BinnedObject, f::Function) =
    set_values!(bo, (first(centers(bo, 1)), last(centers(bo, 1))), f)

"""
    set_values!(target::BinnedObject, source::BinnedObject; rescale_bins=1.0, rescale_values=1.0)

Set `target` values by linearly interpolating `source` at each target bin center.
Outside the source domain, constant extrapolation (boundary values) is used.
Only 1D binned objects are supported.

- `rescale_bins`: source bin centers are multiplied by this factor before
  interpolation. Useful for reusing log-weights from a system whose domain
  is in absolute coordinates (e.g. `E`): pass `rescale_bins = N_target / N_source`.
- `rescale_values`: interpolated values are multiplied by this factor.
  Useful when the log-weight magnitude scales with system size.
"""
function set_values!(target::BinnedObject, source::BinnedObject;
                     rescale_bins::Real=1.0, rescale_values::Real=1.0)
    ndims(target.values) == 1 ||
        throw(ArgumentError("`set!` with interpolation currently supports only 1D binned objects"))
    ndims(source.values) == 1 ||
        throw(ArgumentError("`set!` with interpolation currently supports only 1D binned objects"))

    src_cs = centers(source, 1)
    src_vs = source.values
    n_src  = length(src_cs)
    n_src >= 2 || throw(ArgumentError("source must have at least 2 bins for interpolation"))

    rb = Float64(rescale_bins)
    rv = Float64(rescale_values)
    tgt_cs = centers(target, 1)

    @inbounds for i in eachindex(tgt_cs)
        x = tgt_cs[i]
        if x <= src_cs[1] * rb
            target.values[i] = src_vs[1] * rv
        elseif x >= src_cs[n_src] * rb
            target.values[i] = src_vs[n_src] * rv
        else
            j = searchsortedlast(src_cs, x / rb)
            t = (x / rb - src_cs[j]) / (src_cs[j+1] - src_cs[j])
            target.values[i] = ((1 - t) * src_vs[j] + t * src_vs[j+1]) * rv
        end
    end

    return nothing
end

# Plotting
@recipe function f(bo::BinnedObject{1})
    seriestype --> :path
    centers(bo, 1), bo.values
end
