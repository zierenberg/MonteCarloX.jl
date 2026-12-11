#### Reweighting ####
#
# Importance-sampling reweighting: turn samples drawn under a `source` ensemble into
# expectations under a `target` ensemble. Everything is kept in log space (offset-free,
# overflow-safe); the linear weights are materialized only on demand via `weights`.

"""
    ImportanceWeights(logw::AbstractVector{<:Real})

Per-sample log importance weights produced by [`reweight`](@ref):
`gᵢ = logweight(target, argᵢ) - logweight(source, argᵢ)`.

Stored in log space (offset-free, overflow-safe). The log of the summed weights
`log_sum_weights = log Σᵢ exp(gᵢ)` is computed once at construction via [`log_sum`](@ref) and
reused by `weights`, [`log_normalization`](@ref) and [`ess`](@ref).

Use `weights` to obtain the actual (self-normalized) linear weights for use with
StatsBase, e.g. `mean(A, weights(iw))`, `var(A, weights(iw))`.
"""
struct ImportanceWeights{T<:Real,V<:AbstractVector{T}}
    logw::V
    log_sum_weights::T
end

function ImportanceWeights(logw::AbstractVector{<:Real})
    isempty(logw) && throw(ArgumentError("logw must be non-empty"))
    return ImportanceWeights(logw, log_sum(logw))
end

Base.length(iw::ImportanceWeights) = length(iw.logw)

"""
    reweight(args, source) -> ImportanceWeights
    reweight(args, source, target) -> ImportanceWeights
    reweight(args, source => target)

Log importance weights that reweight samples drawn under `source` to expectations under
`target`, evaluated on the recorded `args` — the coordinate each ensemble's `logweight`
consumes (e.g. energies for a `BoltzmannEnsemble`, or the multicanonical coordinate).

With no `target`, the source bias is simply stripped, so `reweight(args, source)`
strips the `source` weighting (`wᵢ ∝ exp(-logweight(source, argᵢ))`) — recovering the
unbiased density, e.g. the density of states from a multicanonical run.

`source` and `target` may be distributions (with Distributions.jl loaded),
`AbstractLogWeight`s, or bare callables. Callables must return log-weights, not densities.
The unified log-weight view serves statistical
mechanics (`BoltzmannEnsemble`, `MulticanonicalEnsemble`) and Bayesian inference
(a log-posterior).

Argument-order convention: ENSEMBLE pairs follow the flow order, source → target — also
available as the self-documenting Pair form `reweight(args, source => target)`. (State
pairs, e.g. in `accept!`, follow the acceptance-ratio order — numerator first — instead.)

```julia
w      = reweight(energies, BoltzmannEnsemble(β=0.40) => BoltzmannEnsemble(β=0.44))
mean_E = mean(energies, weights(w))
logZ   = log_normalization(w)          # log(Z_target / Z_source)
neff   = ess(w)
```
"""
function reweight(args, source, target)
    s, t = _as_logweight(source), _as_logweight(target)
    return ImportanceWeights([logweight(t, a) - logweight(s, a) for a in args])
end

function reweight(args, source)
    s = _as_logweight(source)
    return ImportanceWeights([-logweight(s, a) for a in args])
end
reweight(args, (source, target)::Pair) = reweight(args, source, target)

"""
    reweight(logdensity::BinnedObject, logw::AbstractVector) -> ImportanceWeights

Per-bin importance weights from a binned log-density (e.g. a log-DOS) and an additional
log-weight aligned with `centers(logdensity)`: `gᵢ = logdensity.values[i] + logw[i]`.
Bins with non-finite log-density (`NaN` or `-Inf`, marking empty or forbidden bins)
receive zero weight.

The canonical distribution and mean energy at inverse temperature `β` from an exact
log-DOS read

```julia
logdos = logdos_exact_ising2D(L)
E      = centers(logdos)
P      = weights(reweight(logdos, -β .* E))   # P(E), sums to 1
mean_E = mean(E, P)
```
"""
function reweight(logdensity::BinnedObject, logw::AbstractVector)
    length(logw) == length(logdensity.values) ||
        throw(DimensionMismatch("logw must match the number of bins"))
    g = [isfinite(lg) ? lg + lw : -Inf for (lg, lw) in zip(logdensity.values, logw)]
    any(isfinite, g) || throw(ArgumentError("log-density has no finite entries"))
    return ImportanceWeights(g)
end

"""
    weights(iw::ImportanceWeights) -> StatsBase.AnalyticWeights

Self-normalized importance weights `exp(gᵢ - logZ)` (summing to 1) as StatsBase
`AnalyticWeights`, ready for `mean(A, weights(iw))`, `var`, `std`, `quantile`, …

`AnalyticWeights` gives the effective-sample-size (reliability) variance correction, which
is the correct one for importance weights and matches [`ess`](@ref).
"""
StatsBase.weights(iw::ImportanceWeights) = AnalyticWeights(exp.(iw.logw .- iw.log_sum_weights))

"""
    log_normalization(iw::ImportanceWeights) -> Real

`log(Z_target / Z_source) = logsumexp(g) - log N`, the self-normalized importance-sampling
estimate of the ratio of normalizing constants (free-energy difference / log-evidence ratio).
"""
log_normalization(iw::ImportanceWeights) = iw.log_sum_weights - log(length(iw))

"""
    ess(iw::ImportanceWeights) -> Real

Kish effective sample size `(Σ wᵢ)² / Σ wᵢ²`, computed in log space. Ranges from 1
(one sample dominates) to `length(iw)` (uniform weights). A value ≪ `length(iw)` signals
that the source and target distributions overlap too little for reliable reweighting.
"""
ess(iw::ImportanceWeights) = exp(2 * iw.log_sum_weights - log_sum(2 .* iw.logw))

"""
    wham(histograms, sources; n_iters=:auto, tol=1e-8, max_iters=100_000, return_logz=false)

Estimate a common log-density from multiple histograms. WHAM means *weighted
histogram analysis method*: histogram `Hᵢ(x)` contains samples drawn from source
distribution `pᵢ(x) ∝ exp(bᵢ(x))`, where `bᵢ(x) = logweight(sources[i], x)`.

The estimator solves the coupled equations

```math
g(x) = \\frac{\\sum_i H_i(x)}{\\sum_i N_i\\exp[b_i(x)-\\log Z_i]},
\\qquad
Z_i = \\sum_x g(x)\\exp[b_i(x)],
```

iteratively in log space. Thus `log Zᵢ` are fitted normalization constants,
not values that need to be supplied or matched between histograms. `sources[i]`
may be any `AbstractLogWeight` or callable accepted by [`reweight`](@ref), so
WHAM is not limited to Boltzmann weights. Histograms must be one-dimensional and non-empty;
they may cover **different slices of one shared grid**, which is what lets windowed
Wang-Landau runs be combined without any padding. Empty bins are omitted from the result.

By default (`n_iters=:auto`) the iteration runs to self-consistency: it stops once
no `log Zᵢ` changes by more than `tol` in one iteration, capped at `max_iters`
(with a warning if the cap is hit before `tol` — raise `max_iters` then). A fixed
integer `n_iters` runs exactly that many iterations; beware that this can silently
under-converge when the fitted `log Zᵢ` spread is large (e.g. deep low-temperature
tails), biasing the poorly-overlapping bins. `tol` and `max_iters` only apply to
`:auto`.

Returns `(x, log_g)`, normalized only up to the unavoidable additive constant.
Set `return_logz=true` to additionally return the fitted `log Z` values.
"""
function wham(histograms::AbstractVector{<:BinnedObject}, sources::AbstractVector;
             n_iters::Union{Int,Symbol}=:auto, tol::Real=1e-8, max_iters::Int=100_000,
             return_logz::Bool=false)
    n_iters isa Int || n_iters === :auto ||
        throw(ArgumentError("n_iters must be an Int or :auto"))
    isempty(histograms) && throw(ArgumentError("histograms must be non-empty"))
    length(histograms) == length(sources) ||
        throw(DimensionMismatch("one source is required per histogram"))
    all(length(h.bins) == 1 for h in histograms) ||
        throw(ArgumentError("WHAM requires one-dimensional histograms"))

    # Histograms need not cover the same range: replica-exchange windows each see a slice of one
    # common grid, and outside its own slice a source has no counts and `-Inf` bias, so it drops
    # out of both sums on its own. Nothing has to be padded by the caller -- the counts matrix is
    # assembled on the union of the bin centres, zero where a histogram has no bin.
    grid = sort!(unique(reduce(vcat, (Float64.(centers(h)) for h in histograms))))
    counts = zeros(Float64, length(grid), length(histograms))
    for (j, h) in enumerate(histograms)
        cs = Float64.(centers(h))
        lo = searchsortedfirst(grid, first(cs))
        hi = lo + length(cs) - 1
        (hi <= length(grid) && grid[lo:hi] == cs) || throw(DimensionMismatch(
            "histogram $j does not sit on the same grid as the others: its bin centres are not " *
            "a contiguous run of the shared grid"))
        counts[lo:hi, j] = Float64.(h.values)
    end

    totals = vec(sum(counts; dims=1))
    any(iszero, totals) && throw(ArgumentError("histograms must contain at least one sample each"))
    observed = vec(sum(counts; dims=2)) .> 0
    x = grid[observed]
    counts = counts[observed, :]
    log_sources = [_as_logweight(source) for source in sources]
    log_bias = [logweight(source, xᵢ) for xᵢ in x, source in log_sources]

    log_g = log.(vec(sum(counts; dims=2)))
    log_z = zeros(Float64, length(sources))
    auto = n_iters === :auto
    Δ = Inf
    for _ in 1:(auto ? max_iters : n_iters)
        for i in eachindex(x)
            denominator = -Inf
            @inbounds for j in eachindex(sources)
                denominator = log_sum(denominator,
                    log(totals[j]) + log_bias[i, j] - log_z[j])
            end
            log_g[i] = log(sum(counts[i, :])) - denominator
        end
        Δ = 0.0
        for j in eachindex(sources)
            z = -Inf
            @inbounds for i in eachindex(x)
                z = log_sum(z, log_g[i] + log_bias[i, j])
            end
            Δ = max(Δ, abs(z - log_z[j]))
            log_z[j] = z
        end
        auto && Δ < tol && break
    end
    auto && Δ >= tol && @warn "wham(n_iters=:auto) hit max_iters=$max_iters before reaching tol=$tol (Δ=$Δ)"
    result = (x, log_g .- minimum(log_g))
    return return_logz ? (result..., log_z) : result
end

"""Temperature convenience form using Boltzmann source ensembles."""
wham(histograms::AbstractVector{<:BinnedObject}, kT::AbstractVector{<:Real}; kwargs...) =
    wham(histograms, [BoltzmannEnsemble(β=inv(t)) for t in kT]; kwargs...)
