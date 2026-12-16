"""
    LinearLogWeight([obs,] slope)

A linear log-weight is a log-weight of the form `logweight(x) = slope * x`, e.g. `logweight(x) = -β * E` for a Boltzmann distribution (`BoltzmannEnsemble(β)`).
This is the simplest form of a log-weight, and the one for which a bare delta suffices.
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

Coefficient of a linear log-weight; extends `StatsBase.coef`.
"""
@inline StatsBase.coef(lw::LinearLogWeight) = lw.slope

@inline logweight(lw::LinearLogWeight, x::Real) = lw.slope * x
@inline logweight(lw::LinearLogWeight, x::AbstractArray) = lw.slope * sum(x)