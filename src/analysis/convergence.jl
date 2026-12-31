"""
    ess(samples) -> Float64

Effective sample size of one chain, `length(samples) / (2 * autocorrelation_time(samples))` --
the honest number of independent draws behind an estimate. Equals `length(samples)` for an
uncorrelated chain and shrinks as autocorrelation grows.

Distinct from [`ess(::ImportanceWeights)`](@ref), which measures weight concentration rather
than autocorrelation.
"""
ess(samples::AbstractVector{<:Real}) =
    length(samples) / (2 * autocorrelation_time(samples))

"""
    rhat(chains) -> Float64

Gelman-Rubin potential scale reduction factor over several independent scalar chains:

```math
\\hat R = \\sqrt{\\frac{\\frac{N-1}{N} W + \\frac{1}{N} B}{W}},
```

with `W` the mean within-chain variance and `B = N \\cdot \\mathrm{var}` of the chain means. It
falls to 1 as the chains mix to a common distribution; above ``\\approx 1.01`` they have not.
The chains are truncated to the shortest, and `W = 0` returns 1.
"""
function rhat(chains::AbstractVector{<:AbstractVector{<:Real}})
    M = length(chains)
    M >= 2 || throw(ArgumentError("rhat needs at least 2 chains"))
    N = minimum(length, chains)
    N >= 2 || throw(ArgumentError("rhat needs chains of length >= 2"))
    means = [mean(view(c, 1:N)) for c in chains]
    vars  = [var(view(c, 1:N))  for c in chains]
    W = mean(vars)
    B = N * var(means)
    W > 0 || return 1.0
    var_plus = (N - 1) / N * W + B / N
    return sqrt(var_plus / W)
end
