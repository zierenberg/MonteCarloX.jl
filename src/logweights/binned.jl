"""
    BinnedLogWeight([obs,] logweight)

Tabulated log-weight over a [`BinnedObject`](@ref); `logweight` may also be bin edges. Indexing
and `values` / `centers` reach the values, so the weights can be read and set in place.
Nonlinear: acceptance needs both endpoints.
"""
abstract type AbstractBinnedLogWeight <: AbstractLogWeight end

struct BinnedLogWeight{name,BO<:BinnedObject} <: AbstractBinnedLogWeight
    logweight::BO
end

BinnedLogWeight(obs::Symbol, logweight::BinnedObject) =
    BinnedLogWeight{obs,typeof(logweight)}(logweight)
BinnedLogWeight(obs::Symbol, bins; init::Real=0.0, boundary::AbstractBoundary=NegInfBoundary()) =
    BinnedLogWeight(obs, BinnedObject(bins, float(init); boundary=boundary))
BinnedLogWeight(logweight::BinnedObject) = BinnedLogWeight(DEFAULT_OBSERVABLE, logweight)
BinnedLogWeight(bins; kwargs...) = BinnedLogWeight(DEFAULT_OBSERVABLE, bins; kwargs...)

@inline obsname(::BinnedLogWeight{name}) where {name} = name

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
@inline indomain(lw::AbstractBinnedLogWeight) = isfinite.(values(lw))
@inline domain(lw::AbstractBinnedLogWeight) = domain(_binned_object(lw))
@inline domain(lw::AbstractBinnedLogWeight, dim::Int) = domain(_binned_object(lw), dim)

@inline set_values!(lw::BinnedLogWeight, args...; kwargs...) =
    set_values!(lw.logweight, args...; kwargs...)
