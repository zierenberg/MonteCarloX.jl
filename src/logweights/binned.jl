"""
    BinnedLogWeight([obs,] table)

Tabulated log-weight over a [`BinnedObject`](@ref); `table` may also be bin edges. Indexing
and `get_values` / `get_centers` reach the table, so the weights can be read and set in place.
Nonlinear: acceptance needs both endpoints.
"""
struct BinnedLogWeight{name,BO<:BinnedObject} <: AbstractLogWeight
    table::BO
end

BinnedLogWeight(obs::Symbol, table::BinnedObject) = BinnedLogWeight{obs,typeof(table)}(table)
BinnedLogWeight(obs::Symbol, bins; init::Real=0.0, boundary::AbstractBoundary=NegInfBoundary()) =
    BinnedLogWeight(obs, BinnedObject(bins, float(init); boundary=boundary))
BinnedLogWeight(table::BinnedObject) = BinnedLogWeight(DEFAULT_OBSERVABLE, table)
BinnedLogWeight(bins; kwargs...) = BinnedLogWeight(DEFAULT_OBSERVABLE, bins; kwargs...)

@inline obsname(::BinnedLogWeight{name}) where {name} = name

@inline logweight(lw::BinnedLogWeight, x) = lw.table(x)

@inline table(lw::BinnedLogWeight) = lw.table
@inline Base.getindex(lw::BinnedLogWeight, x) = lw.table[x]
@inline Base.setindex!(lw::BinnedLogWeight, v, x) = (lw.table[x] = v)
@inline get_values(lw::BinnedLogWeight) = get_values(lw.table)
@inline get_centers(lw::BinnedLogWeight, dim::Int=1) = get_centers(lw.table, dim)
@inline get_edges(lw::BinnedLogWeight, dim::Int=1) = get_edges(lw.table, dim)
@inline support(lw::BinnedLogWeight, dim::Int=1) = support(lw.table, dim)
@inline set!(lw::BinnedLogWeight, args...; kwargs...) = set!(lw.table, args...; kwargs...)
