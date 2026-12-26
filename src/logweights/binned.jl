"""
    AbstractBinnedLogWeight

A log-weight tabulated over a [`BinnedObject`](@ref): [`BinnedLogWeight`](@ref) for a fixed
table, [`AdaptiveLogWeight`](@ref) for one that learns. Both answer `_binned_object`, and
everything below is written against that -- indexing by coordinate, `values`, `centers`,
`bin_edges`, `domain` and [`indomain`](@ref).
"""
abstract type AbstractBinnedLogWeight <: AbstractLogWeight end

"""
    BinnedLogWeight([obs,] logweight)

Tabulated log-weight over a [`BinnedObject`](@ref); `logweight` may also be bin edges. Indexing
and `values` / `centers` reach the values, so the weights can be read and set in place.
Nonlinear: acceptance needs both endpoints.
"""
struct BinnedLogWeight{name,BO<:BinnedObject} <: AbstractBinnedLogWeight
    logweight::BO
end

BinnedLogWeight(obs::Symbol, logweight::BinnedObject) =
    BinnedLogWeight{obs,typeof(logweight)}(logweight)
BinnedLogWeight(obs::Symbol, bins; init::Real=0.0, boundary::AbstractBoundary=NegInfBoundary()) =
    BinnedLogWeight(obs, BinnedObject(bins, float(init); boundary=boundary))
BinnedLogWeight(logweight::BinnedObject) = BinnedLogWeight(DEFAULT_OBSERVABLE, logweight)
BinnedLogWeight(bins; kwargs...) = BinnedLogWeight(DEFAULT_OBSERVABLE, bins; kwargs...)

@inline observable(::BinnedLogWeight{name}) where {name} = name

@inline logweight(lw::BinnedLogWeight, x) = lw.logweight(x)
@inline _binned_object(lw::BinnedLogWeight) = lw.logweight

@inline Base.getindex(lw::AbstractBinnedLogWeight, xs::Vararg{Real,N}) where N =
    getindex(_binned_object(lw), xs...)
@inline Base.setindex!(lw::AbstractBinnedLogWeight, v, xs::Vararg{Real,N}) where N =
    setindex!(_binned_object(lw), v, xs...)
@inline Base.values(lw::AbstractBinnedLogWeight) = values(_binned_object(lw))
@inline centers(lw::AbstractBinnedLogWeight) = centers(_binned_object(lw))
@inline centers(lw::AbstractBinnedLogWeight, dim::Int) = centers(_binned_object(lw), dim)
@inline bin_edges(lw::AbstractBinnedLogWeight) = bin_edges(_binned_object(lw))
@inline bin_edges(lw::AbstractBinnedLogWeight, dim::Int) = bin_edges(_binned_object(lw), dim)

"""
    indomain(lw) -> BitArray

Mask over bins, `true` where the target allows the bin, meaning its log-weight is finite. Where
`domain` is every bin the table covers, this is the narrower set the walker can actually reach: a
bin at `-Inf` carries no weight, so no amount of sampling will fill it. A spin model whose
spectrum has gaps (no state has `E = 2L^2 - 4`) says so by setting those bins to `-Inf`, one
declaration in the weight that the sampler and every diagnostic then honour, rather than a mask
the caller must remember to pass. Such bins drop out of [`flatness`](@ref) and of anything else
that asks what was expected.

This is what to index with when reading the counts out, since centres and counts must be
indexed together:

```julia
lw = logweight(sampler)
m  = indomain(lw)
plot(centers(lw)[m], Histogram(sampler).weights[m])
```

Not to be confused with [`sampled`](@ref), which says where the walker *has been*; this says
where it is *allowed*.
"""
@inline indomain(lw::AbstractBinnedLogWeight) = isfinite.(values(lw))
@inline domain(lw::AbstractBinnedLogWeight) = domain(_binned_object(lw))
@inline domain(lw::AbstractBinnedLogWeight, dim::Int) = domain(_binned_object(lw), dim)

@inline set_values!(lw::BinnedLogWeight, args...; kwargs...) =
    set_values!(lw.logweight, args...; kwargs...)
