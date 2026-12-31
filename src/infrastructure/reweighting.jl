"""
    ImportanceWeights(logw)

Per-sample log importance weights, as [`reweight`](@ref) returns them:
`gᵢ = logweight(target, argᵢ) - logweight(source, argᵢ)`. Kept in log space, so nothing
overflows and no offset need be chosen; `log Σᵢ exp(gᵢ)` is computed once at construction
([`log_sum`](@ref)) and reused by `weights`, [`log_normalization`](@ref) and [`ess`](@ref).

`weights(iw)` materializes the linear, self-normalized weights for StatsBase:
`mean(A, weights(iw))`, `var(A, weights(iw))`.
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
    reweight(args, source)                    -> ImportanceWeights
    reweight(args, source => target)          -> ImportanceWeights
    reweight(logdensity::BinnedObject, logw)  -> ImportanceWeights

One log weight per sample, `gᵢ = logweight(target, argᵢ) - logweight(source, argᵢ)`. Averaging
with them turns samples drawn under `source` into expectations under `target`. Without a `target`
only the source bias is removed, `gᵢ = -logweight(source, argᵢ)`, recovering the unbiased density
such as the density of states of a multicanonical run.

`args` is what the log-weights are evaluated on: the coordinate each one consumes, such as
energies for a `BoltzmannEnsemble` or a parameter vector for a log-posterior. A binned
log-density (a log-DOS) takes its place together with a log-weight aligned to its `centers`,
giving `gᵢ = logdensity.values[i] + logw[i]`, with no weight where the log-density is not finite.

`source` and `target` may be `AbstractLogWeight`s, distributions (with Distributions.jl loaded),
or bare callables returning log-weights, not densities. The pair reads in flow order and is the
only two-ensemble form: two positionals would silently invert the result if swapped.

```julia
w      = reweight(energies, BoltzmannEnsemble(β=0.40) => BoltzmannEnsemble(β=0.44))
mean_E = mean(energies, weights(w))
logZ   = log_normalization(w)                 # log(Z_target / Z_source)

logdos = logdos_exact_ising2D(L); E = centers(logdos)
P      = weights(reweight(logdos, -β .* E))   # P(E), sums to 1
```
"""
function reweight(args, (source, target)::Pair)
    s, t = _as_logweight(source), _as_logweight(target)
    return ImportanceWeights([logweight(t, a) - logweight(s, a) for a in args])
end

function reweight(args, source)
    s = _as_logweight(source)
    return ImportanceWeights([-logweight(s, a) for a in args])
end

function reweight(logdensity::BinnedObject, logw::AbstractVector)
    length(logw) == length(logdensity.values) ||
        throw(DimensionMismatch("logw must match the number of bins"))
    g = [isfinite(lg) ? lg + lw : -Inf for (lg, lw) in zip(logdensity.values, logw)]
    any(isfinite, g) || throw(ArgumentError("log-density has no finite entries"))
    return ImportanceWeights(g)
end

"""
    weights(iw::ImportanceWeights) -> StatsBase.AnalyticWeights

Self-normalized importance weights `exp(gᵢ - logZ)`, summing to 1, as StatsBase
`AnalyticWeights` -- whose reliability variance correction is the right one for importance
weights and matches [`ess`](@ref). Ready for `mean(A, weights(iw))`, `var`, `std`, `quantile`.
"""
StatsBase.weights(iw::ImportanceWeights) = AnalyticWeights(exp.(iw.logw .- iw.log_sum_weights))

"""
    log_normalization(iw::ImportanceWeights) -> Real

`log(Z_target / Z_source) = logsumexp(g) - log N`: the self-normalized estimate of the ratio of
normalizing constants, i.e. a free-energy difference or log-evidence ratio.
"""
log_normalization(iw::ImportanceWeights) = iw.log_sum_weights - log(length(iw))

"""
    ess(iw::ImportanceWeights) -> Real

Kish effective sample size `(Σ wᵢ)² / Σ wᵢ²`, in log space: 1 when one sample dominates,
`length(iw)` for uniform weights. Far below `length(iw)` means source and target overlap too
little to reweight reliably.
"""
ess(iw::ImportanceWeights) = exp(2 * iw.log_sum_weights - log_sum(2 .* iw.logw))

#### WHAM ####

function _wham_cells(histograms::AbstractVector{<:BinnedObject})
    N = length(first(histograms).bins)
    grids = ntuple(N) do d
        sort!(unique(reduce(vcat, (Float64.(centers(h, d)) for h in histograms))))
    end
    dims = length.(grids)
    counts = zeros(Float64, prod(dims), length(histograms))
    linear = LinearIndices(dims)
    for (j, h) in enumerate(histograms)
        offsets = ntuple(N) do d
            cs = Float64.(centers(h, d))
            lo = searchsortedfirst(grids[d], first(cs))
            hi = lo + length(cs) - 1
            (hi <= dims[d] && grids[d][lo:hi] == cs) || throw(DimensionMismatch(
                "histogram $j does not sit on the same grid as the others along axis $d: its " *
                "bin centres are not a contiguous run of the shared grid"))
            lo
        end
        vals = values(h)
        @inbounds for I in CartesianIndices(vals)
            counts[linear[ntuple(d -> offsets[d] + I[d] - 1, N)...], j] = Float64(vals[I])
        end
    end
    return grids, counts
end

@inline _wham_coordinate(grids, cell, ::Tuple{}) = @inbounds grids[1][cell[1]]
@inline _wham_coordinate(grids, cell, names::NTuple{N,Symbol}) where {N} =
    NamedTuple{names}(ntuple(d -> (@inbounds grids[d][cell[d]]), N))

"""
    wham(histograms, sources; n_iters = :auto, tol = 1e-8, max_iters = 100_000,
         return_logz = false)

One common log-density from several histograms (*weighted histogram analysis method*): histogram
`Hᵢ(x)` holds samples drawn under `pᵢ(x) ∝ exp(bᵢ(x))`, with `bᵢ(x) = logweight(sources[i], x)`.
It solves

```math
g(x) = \\frac{\\sum_i H_i(x)}{\\sum_i N_i\\exp[b_i(x)-\\log Z_i]},
\\qquad
Z_i = \\sum_x g(x)\\exp[b_i(x)],
```

iteratively in log space, so the `log Zᵢ` are fitted rather than supplied or matched by hand.
`sources` are any log-weights [`reweight`](@ref) accepts, so WHAM is not limited to Boltzmann
weights. Histograms must be non-empty and of one shared dimension, and may cover **different
slices of one shared grid** along every axis, which is what combines windowed Wang-Landau runs
without padding. Empty bins are dropped.

A coordinate is the bin centre in one dimension, as `x` returns it. In `N` dimensions it is a
`NamedTuple` keyed by the sources' [`observables`](@ref) in axis order -- the form a
[`CompositeLogWeight`](@ref) over several observables evaluates -- so parallel tempering in one
parameter and Wang-Landau in another need no special case.

`:auto` iterates until no `log Zᵢ` moves by more than `tol`, capped at `max_iters` and warning if
that cap comes first. A fixed `n_iters` runs exactly that many and can silently under-converge
where the fitted `log Zᵢ` spread is large (a deep low-temperature tail), biasing the
poorly-overlapping bins; `tol` and `max_iters` then do nothing.

Returns `(x, log_g)` up to an additive constant, and the fitted `log Z` as well when
`return_logz = true`.
"""
function wham(histograms::AbstractVector{<:BinnedObject}, sources::AbstractVector;
             n_iters::Union{Int,Symbol}=:auto, tol::Real=1e-8, max_iters::Int=100_000,
             return_logz::Bool=false)
    n_iters isa Int || n_iters === :auto ||
        throw(ArgumentError("n_iters must be an Int or :auto"))
    isempty(histograms) && throw(ArgumentError("histograms must be non-empty"))
    length(histograms) == length(sources) ||
        throw(DimensionMismatch("one source is required per histogram"))
    N = length(first(histograms).bins)
    all(length(h.bins) == N for h in histograms) || throw(ArgumentError(
        "every histogram must have the same number of dimensions; got " *
        "$(length.(getfield.(histograms, :bins)))"))

    log_sources = [_as_logweight(source) for source in sources]
    names = N == 1 ? () : observables(first(log_sources))
    N == 1 || length(names) == N || throw(ArgumentError(
        "a $(N)-dimensional histogram needs sources over $(N) observables, in axis order; " *
        "the first declares $(names)"))

    grids, counts = _wham_cells(histograms)
    totals = vec(sum(counts; dims=1))
    any(iszero, totals) && throw(ArgumentError("histograms must contain at least one sample each"))
    observed = findall(>(0), vec(sum(counts; dims=2)))
    cells = CartesianIndices(length.(grids))
    x = [_wham_coordinate(grids, cells[k], names) for k in observed]
    counts = counts[observed, :]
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
    auto && Δ >= tol && @warn(
        "wham(n_iters=:auto) hit max_iters=$max_iters before reaching tol=$tol (Δ=$Δ)")
    result = (x, log_g .- minimum(log_g))
    return return_logz ? (result..., log_z) : result
end
