module LogDensityProblemsExt

# Bridge a MonteCarloX `FunctionLogWeight` to the LogDensityProblems.jl interface, so a
# Bayesian target expressed as a `logweight` over a parameter vector can be handed to
# gradient-based samplers (AdvancedHMC/NUTS, DynamicHMC) and AD packages. Requires the
# log-weight's `dimension` to be set. Auto-loaded when both MonteCarloX and
# LogDensityProblems are present. Order-0 only — an AD package (e.g. via
# LogDensityProblemsAD) supplies the gradient.

using MonteCarloX: FunctionLogWeight, logweight
import LogDensityProblems as LDP

LDP.capabilities(::Type{<:FunctionLogWeight}) = LDP.LogDensityOrder{0}()
LDP.logdensity(e::FunctionLogWeight, x)       = logweight(e, x)
function LDP.dimension(e::FunctionLogWeight)
    e.dimension === nothing && throw(ArgumentError(
        "this log-weight has no dimension; construct it as " *
        "FunctionLogWeight(logposterior; dimension = d) to use it with gradient-based samplers"))
    return e.dimension
end

end # module LogDensityProblemsExt
