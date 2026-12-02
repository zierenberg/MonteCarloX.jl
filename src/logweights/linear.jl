"""
    LinearLogWeight([obs,] slope)

`logweight(x) = slope * x`. The one log-weight for which a bare delta suffices.
`BoltzmannEnsemble(β)` is this with `slope = -β` on `:E`.
"""
struct LinearLogWeight{name,T<:Real} <: AbstractLogWeight
    slope::T
end

LinearLogWeight(obs::Symbol, slope::Real) = LinearLogWeight{obs,typeof(slope)}(slope)
LinearLogWeight(slope::Real) = LinearLogWeight(DEFAULT_OBSERVABLE, slope)

@inline obsname(::LinearLogWeight{name}) where {name} = name
@inline islinear(::LinearLogWeight) = true
"""
    coef(lw)

Coefficient of a linear log-weight; extends `StatsBase.coef`.
"""
@inline StatsBase.coef(lw::LinearLogWeight) = lw.slope

@inline logweight(lw::LinearLogWeight, x::Real) = lw.slope * x
@inline logweight(lw::LinearLogWeight, x::AbstractArray) = lw.slope * sum(x)
@inline delta_logweight(lw::LinearLogWeight, Δ) = lw.slope * Δ
@inline delta_logweight(lw::LinearLogWeight, old, new) = lw.slope * (new - old)
