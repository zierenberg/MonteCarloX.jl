"""
    FunctionLogWeight([obs,] f; dimension=nothing)

Log-weight from an arbitrary callable — a Bayesian log-posterior, or any `x -> ln w(x)`.
Unnormalized by construction. Accepted directly wherever a log-weight is expected, so
`MetropolisHastingsAlgorithm(rng, logposterior)` needs no wrapper at the call site.

`dimension` is only for the `LogDensityProblems` bridge, which gradient-based samplers
(AdvancedHMC, DynamicHMC) require; MonteCarloX's own samplers never need it.
"""
struct FunctionLogWeight{name,F} <: AbstractLogWeight
    f::F
    dimension::Union{Int,Nothing}
end

FunctionLogWeight(obs::Symbol, f; dimension::Union{Integer,Nothing}=nothing) =
    FunctionLogWeight{obs,typeof(f)}(f, dimension === nothing ? nothing : Int(dimension))
FunctionLogWeight(f; kwargs...) = FunctionLogWeight(DEFAULT_OBSERVABLE, f; kwargs...)

@inline obsname(::FunctionLogWeight{name}) where {name} = name
@inline logweight(lw::FunctionLogWeight, x) = lw.f(x)
@inline delta_logweight(lw::FunctionLogWeight, old, new) = lw.f(new) - lw.f(old)
@inline dimension(lw::FunctionLogWeight) = lw.dimension

@inline _as_logweight(f) = FunctionLogWeight(f)
