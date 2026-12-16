"""
    FunctionLogWeight([obs,] f; dimension=nothing)

Log-weight from an arbitrary callable, e.g., a Bayesian log-posterior or any `x -> ln w(x)`.
Unnormalized by construction. A callable passed where a log-weight is expected is wrapped in one
automatically, so `MetropolisHastingsSampler(rng, logposterior)` needs no wrapper at the call site.

`dimension` is only for the `LogDensityProblems` bridge, which gradient-based samplers
(AdvancedHMC, DynamicHMC) require; MonteCarloX's own samplers never need it.
"""
struct FunctionLogWeight{name,F} <: AbstractLogWeight
    f::F
    dimension::Union{Int,Nothing}
end

function FunctionLogWeight(obs::Symbol, f; dimension::Union{Integer,Nothing}=nothing)
    isempty(methods(f)) && throw(ArgumentError(
        "a log-weight or a callable is expected; got $(typeof(f)). A constant slope is " *
        "BoltzmannEnsemble(β = …) or LinearLogWeight(slope), a table BinnedLogWeight(bins)."))
    return FunctionLogWeight{obs,typeof(f)}(f, dimension === nothing ? nothing : Int(dimension))
end
FunctionLogWeight(f; kwargs...) = FunctionLogWeight(DEFAULT_OBSERVABLE, f; kwargs...)

@inline observable(::FunctionLogWeight{name}) where {name} = name
@inline logweight(lw::FunctionLogWeight, x) = lw.f(x)
@inline dimension(lw::FunctionLogWeight) = lw.dimension

@inline _as_logweight(f) = FunctionLogWeight(f)
