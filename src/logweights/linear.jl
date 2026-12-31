"""
    LinearLogWeight([obs,] slope)

`logweight(x) = slope * x`, as in `-β * E` for a Boltzmann weight
(`BoltzmannEnsemble(β = β)`). The only form where a bare delta determines the acceptance, so
[`islinear`](@ref) holds.
"""
struct LinearLogWeight{name,T<:Real} <: AbstractLogWeight
    slope::T
end

LinearLogWeight(obs::Symbol, slope::Real) = LinearLogWeight{obs,typeof(slope)}(slope)
LinearLogWeight(slope::Real) = LinearLogWeight(DEFAULT_OBSERVABLE, slope)

@inline observable(::LinearLogWeight{name}) where {name} = name
@inline islinear(::LinearLogWeight) = true
"""
    coef(lw)
    coef(lw, observable)

Slope of a linear log-weight, extending `StatsBase.coef`. For a [`CompositeLogWeight`](@ref) it
is the sum of the slopes on one `observable`, or over all terms when every term reads the same
one; a non-linear term in that sum is an error, since it has no slope.
"""
@inline StatsBase.coef(lw::LinearLogWeight) = lw.slope

@inline logweight(lw::LinearLogWeight, x::Real) = lw.slope * x
@inline logweight(lw::LinearLogWeight, x::AbstractArray) = lw.slope * sum(x)