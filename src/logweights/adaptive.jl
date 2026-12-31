"""
    AbstractProtocol

How an [`AdaptiveLogWeight`](@ref) refines its table: `Multicanonical` reshapes it from the
recorded histogram at each [`adapt!`](@ref), `WangLandau` lowers the visited bin as it goes and
shrinks its gain at each `adapt!`, `SAMC` lowers it on a decaying schedule with no iteration
boundary at all. A protocol provides `onvisit!`, and `gain`/`set_gain!` where it has one.
"""
abstract type AbstractProtocol end

function Base.:(==)(a::T, b::T) where {T<:AbstractProtocol}
    all(getfield(a, f) == getfield(b, f) for f in fieldnames(T))
end

"""
    onvisit!(protocol, table, x)

Per-visit table update. Every protocol defines it, a batch protocol with an explicit no-op: there
is no permissive fallback, so a misspelled method is an error rather than a run that never adapts.
"""
onvisit!(p::AbstractProtocol, _table, _x) = throw(ArgumentError(
    "$(nameof(typeof(p))) defines no onvisit!; a protocol that updates nothing per visit says so " *
    "with an explicit no-op method, as Multicanonical does."))

gain(p::AbstractProtocol) = throw(ArgumentError(
    "$(nameof(typeof(p))) has no gain: only protocols that lower the visited bin as they go " *
    "carry one, WangLandau as `logf` and SAMC as its decaying step."))

set_gain!(p::AbstractProtocol, _value) = throw(ArgumentError(
    "$(nameof(typeof(p)))'s gain cannot be set; WangLandau's is the only settable one. " *
    "SAMC's follows t0 / max(t0, t^ζ) on its own and is read with gain(lw)."))

"""
    Multicanonical(n)

Berg-Neuhaus iterative refinement over `n` bins: sample under the current weights, then reshape
them from the recorded histogram. Carries the `n-1` transition slopes and their cumulative
statistical weights between iterations.
"""
mutable struct Multicanonical <: AbstractProtocol
    d_logweight   :: Vector{Float64}
    log_cumweight :: Vector{Float64}
end

Multicanonical(n::Integer) =
    Multicanonical(Vector{Float64}(undef, max(n - 1, 0)), fill(-Inf, max(n - 1, 0)))

# Batch: the reshaping happens in `adapt!`, so a visit updates nothing.
@inline onvisit!(::Multicanonical, _table, _x) = nothing

"""
    WangLandau(; logf = 1.0, power = 0.5)

On-the-fly refinement: every accepted visit lowers that bin's weight by `logf`, and each
[`adapt!`](@ref) shrinks `logf` by `power` and rebases the sampled entries so their minimum is
zero — housekeeping against the drift of per-visit decrements, switched off there with
`rebase = false`.
"""
mutable struct WangLandau <: AbstractProtocol
    logf  :: Float64
    power :: Float64
end

WangLandau(; logf::Real = 1.0, power::Real = 0.5) = WangLandau(Float64(logf), Float64(power))

@inline onvisit!(p::WangLandau, table, x) =
    (_update_bin!(v -> v - p.logf, table, x); nothing)
@inline gain(p::WangLandau) = p.logf
@inline function set_gain!(p::WangLandau, logf::Real)
    p.logf = Float64(logf)
    return p
end

"""
    SAMC(; t0 = 1000.0, ζ = 1.0)

Stochastic approximation (Liang 2007): Wang-Landau with the gain `γ_t = t₀ / max(t₀, tᶻ)`
decaying on its own schedule, so there is no flatness test and no iteration boundary —
convergence follows from the Robbins-Monro conditions rather than from a stopping rule.
"""
mutable struct SAMC <: AbstractProtocol
    t0 :: Float64
    ζ  :: Float64
    t  :: Int
end

SAMC(; t0::Real = 1000.0, ζ::Real = 1.0) = SAMC(Float64(t0), Float64(ζ), 0)

@inline gain(p::SAMC) = p.t0 / max(p.t0, Float64(p.t)^p.ζ)
@inline onvisit!(p::SAMC, table, x) =
    (p.t += 1; _update_bin!(v -> v - gain(p), table, x); nothing)

"""
    AdaptiveLogWeight([obs,] logweight, histogram, protocol)

A log-weight that is learned rather than given: `logweight` is a [`BinnedObject`](@ref) over the
observable `obs`, refined from the run's own visits recorded in `histogram`, a second
[`BinnedObject`](@ref) over the same bins. The `protocol` is the learning rule --
[`Multicanonical`](@ref), [`WangLandau`](@ref) or [`SAMC`](@ref) -- deciding what a visit does and
what an iteration boundary means.

[`record!`](@ref) takes one accepted visit, [`adapt!`](@ref) acts at an iteration boundary, and
[`reset!`](@ref) clears the statistics while keeping the learned table.

The physics names [`MulticanonicalEnsemble`](@ref), [`WangLandauEnsemble`](@ref) and
[`SAMCEnsemble`](@ref) are constructors over this one type, so changing scheme never changes the
sampler.
"""
mutable struct AdaptiveLogWeight{
    name,
    W<:BinnedObject,
    H<:BinnedObject,
    V<:BinnedObject,
    P<:AbstractProtocol,
} <: AbstractBinnedLogWeight
    logweight :: W
    histogram :: H
    visited   :: V
    protocol  :: P
end

function AdaptiveLogWeight(obs::Symbol, logweight::W, histogram::H, protocol::P) where
        {W<:BinnedObject,H<:BinnedObject,P<:AbstractProtocol}
    _assert_same_domain(logweight, histogram)
    visited = similar(histogram, Bool)
    values(visited) .= values(histogram) .> 0
    lw = AdaptiveLogWeight{obs,W,H,typeof(visited),P}(logweight, histogram, visited, protocol)
    protocol isa Multicanonical && _differentiate!(lw)
    return lw
end
AdaptiveLogWeight(logweight::BinnedObject, histogram::BinnedObject, protocol::AbstractProtocol) =
    AdaptiveLogWeight(DEFAULT_OBSERVABLE, logweight, histogram, protocol)

@inline observable(::AdaptiveLogWeight{name}) where {name} = name
@inline isadaptive(::AdaptiveLogWeight) = true
@inline logweight(lw::AdaptiveLogWeight, x) = lw.logweight(x)
@inline histogram(lw::AdaptiveLogWeight) = lw.histogram
@inline visited(lw::AdaptiveLogWeight) = lw.visited
@inline _binned_object(lw::AdaptiveLogWeight) = lw.logweight

@inline gain(lw::AdaptiveLogWeight) = gain(lw.protocol)
@inline set_gain!(lw::AdaptiveLogWeight, value::Real) =
    (set_gain!(lw.protocol, value); lw)

"""
    BinnedLogWeight(lw::AdaptiveLogWeight)

Freeze an adaptive log-weight as a fixed binned term. The bins and values are deep-copied, so
later learning of `lw` cannot change the returned log-weight.
"""
BinnedLogWeight(lw::AdaptiveLogWeight) =
    BinnedLogWeight(observable(lw), deepcopy(lw.logweight))

"""
    MonteCarloX.visited(lw) -> BinnedObject

The `Bool` object marking bins reached in an earlier iteration -- the half of the statistics
that survives [`reset!`](@ref), beside [`MonteCarloX.histogram`](@ref). Read coverage with
[`sampled`](@ref), which adds the current iteration.
"""
visited

"""
    sampled(lw) -> Array{Bool}

Mask over bins sampled in the current or any previous iteration.
"""
sampled(lw::AdaptiveLogWeight) = values(lw.visited) .| (values(lw.histogram) .> 0)

"""
    StatsBase.Histogram(lw)
    StatsBase.Histogram(sampler[, obs])

The recorded counts as a `StatsBase.Histogram` -- the ecosystem's type, so
`plot(Histogram(sampler))` works through its existing recipe and `.weights` / `.edges` read the
counts and bin edges. **Shares** the counts array rather than copying it, so the histogram stays
live while sampling continues; `copy` it to freeze a snapshot.
"""
function StatsBase.Histogram(lw::AdaptiveLogWeight)
    counts = histogram(lw)
    table_values = values(counts)
    edges_per_dim = ntuple(d -> bin_edges(counts, d), ndims(table_values))
    return StatsBase.Histogram(edges_per_dim, table_values, :left, false)
end

"""
    flatness(lw::AdaptiveLogWeight[, window]; criterion = :max_over_mean)

[`flatness`](@ref) of the recorded counts, measured over the bins the target allows
([`allowed`](@ref)) -- so a bin the model forbids by a `-Inf` weight is not held against the
run, while an allowed bin it never reached is.

```julia
flatness(lw; criterion = :mean_over_min) <= 1.2 && break       # the convergence check
flatness(lw, -2L^2:0)                                          # the low-energy half only
```
"""
flatness(lw::AdaptiveLogWeight; kwargs...) =
    flatness(view(values(histogram(lw)), allowed(lw)); kwargs...)

function flatness(lw::AdaptiveLogWeight, window; kwargs...)
    lo, hi = _window(window)
    cs = centers(lw)
    selected = allowed(lw) .& (lo .<= cs) .& (cs .<= hi)
    any(selected) || throw(ArgumentError(
        "no bin the target allows lies in [$lo, $hi]"))
    return flatness(view(values(histogram(lw)), selected); kwargs...)
end

"""
    record!(lw::AdaptiveLogWeight, x)

Record one accepted visit at `x` into the histogram.
For Wang-Landau and SAMC, this also updates the log-weights.
"""
@inline function record!(lw::AdaptiveLogWeight, x)
    _update_bin!(v -> v + one(eltype(values(lw.histogram))), lw.histogram, x)
    onvisit!(lw.protocol, lw.logweight, x)
    return nothing
end

"""
    reset!(lw::AdaptiveLogWeight)

Clear the recorded statistics and keep the learned log-weight -- the multicanonical iteration
boundary. Bins reached so far stay marked, so [`sampled`](@ref) spans every iteration while
[`flatness`](@ref) measures only the current one.
"""
function reset!(lw::AdaptiveLogWeight)
    values(lw.visited) .|= values(lw.histogram) .> 0
    empty!(lw.histogram)
    return nothing
end

"""
    set_values!(ens::AdaptiveLogWeight, args...)

Set log-weight values and synchronize `d_logweight` for multicanonical weights.
Accepts the same arguments as `set_values!(::BinnedObject, ...)`.
`set_values!(ens, f)` applies `f` to every bin center.
"""
function set_values!(ens::AdaptiveLogWeight, args...; kwargs...)
    set_values!(ens.logweight, args...; kwargs...)
    _differentiate!(ens)
    return nothing
end

"""
    adapt!(lw::AdaptiveLogWeight; kwargs...)

Act on an iteration boundary: refine the learned log-weight from the statistics gathered since
the last [`reset!`](@ref). The keywords are the protocol's:

- [`Multicanonical`](@ref): `mode = :simple` subtracts the log-histogram (Berg & Neuhaus 1992);
  `mode = :recursive` averages each slope with the estimates of earlier iterations, weighted by
  the statistics behind them (Berg 1996, Janke 1998), so converged regions are kept rather than
  overwritten.
- [`WangLandau`](@ref): `gain_factor` shrinks `logf`, and `rebase` shifts the sampled entries so
  their minimum is zero.
- [`SAMC`](@ref): none. Its gain decays on its own schedule, so there is no boundary to act on
  and this throws, pointing at [`gain`](@ref) instead.
"""
@inline function adapt!(lw::AdaptiveLogWeight; kwargs...)
    _adapt!(lw.protocol, lw; kwargs...)
    return nothing
end



#### Weight correction helpers ####

"""
    extend!(e::AdaptiveLogWeight, direction::Symbol; anchor::Real, slope::Real, limit::Real=NaN)

Extend logweight by setting a constant `slope` in logspace from `anchor`
toward the domain boundary (or up to `limit`).

- `direction = :low`  — fill from `limit` (or domain start) up to `anchor`
- `direction = :high` — fill from `anchor` to `limit` (or domain end)

Common slopes:
- Boltzmann extension: `slope = -β`
- From neighbors: `slope = (logweight(b) - logweight(a)) / (b - a)`
"""
extend!(e::AdaptiveLogWeight, direction::Symbol; anchor::Real, slope::Real, limit::Real=NaN) =
    _extend!(e.protocol, e, direction; anchor, slope, limit)

function _extend!(::Multicanonical, e::AdaptiveLogWeight, direction::Symbol;
                  anchor::Real, slope::Real, limit::Real=NaN)
    cs = centers(e.logweight, 1)
    n = length(cs)
    # `k` indexes transitions, not bins: d_logweight[k] spans centres k to k+1.
    if direction === :low
        idx_anchor = clamp(searchsortedlast(cs, Float64(anchor)), 1, n)
        idx_limit  = isnan(limit) ? 1 : clamp(searchsortedfirst(cs, Float64(limit)), 1, n)
        k_first = max(idx_limit, 1)
        k_last  = idx_anchor - 1
    elseif direction === :high
        idx_anchor = clamp(searchsortedfirst(cs, Float64(anchor)), 1, n)
        idx_limit  = isnan(limit) ? n : clamp(searchsortedlast(cs, Float64(limit)), 1, n)
        k_first = idx_anchor
        k_last  = idx_limit - 1
    else
        throw(ArgumentError("direction must be :low or :high, got :$(direction)"))
    end

    k_first <= k_last || return nothing

    log_w = values(e)
    @inbounds for k in k_first:k_last
        dx = cs[k+1] - cs[k]
        e.protocol.d_logweight[k] = slope * dx
    end

    # Integrate away from the anchor so its own value is preserved.
    if direction === :low
        @inbounds for k in k_last:-1:k_first
            log_w[k] = log_w[k+1] - e.protocol.d_logweight[k]
        end
    else
        @inbounds for k in k_first:k_last
            log_w[k+1] = log_w[k] + e.protocol.d_logweight[k]
        end
    end
    return nothing
end

"""
    smooth!(e::AdaptiveLogWeight, x_range::Tuple{Real,Real}; window::Int=3)

Smooth the learned weight over `[x_range[1], x_range[2]]` with a rectangular (moving-average)
filter of width `window`, in place.

The filter runs over the *slopes* between adjacent bins, which are then integrated back into the
weight. Those slopes are what the statistics estimate, one per transition, so averaging them
keeps the rise across the window (the barrier height) while a moving average over the weight
itself would flatten it.
"""
smooth!(e::AdaptiveLogWeight, x_range::Tuple{Real,Real}; window::Int=3) =
    _smooth!(e.protocol, e, x_range; window)

function _smooth!(::Multicanonical, e::AdaptiveLogWeight, x_range::Tuple{Real,Real}; window::Int=3)
    window >= 1 || throw(ArgumentError("window must be >= 1"))
    cs = centers(e.logweight, 1)
    n = length(cs)
    n_dlw = n - 1
    x_lo, x_hi = minmax(x_range[1], x_range[2])
    # Map x-range to d_logweight indices
    idx_left = clamp(searchsortedfirst(cs, x_lo), 1, n)
    idx_right = clamp(searchsortedlast(cs, x_hi), 1, n)
    k_left = max(idx_left, 1)
    k_right = min(idx_right - 1, n_dlw)
    k_left <= k_right || return nothing

    hw = div(window, 2)
    original = copy(e.protocol.d_logweight)
    @inbounds for k in k_left:k_right
        lo = max(k - hw, 1)
        hi = min(k + hw, n_dlw)
        s = 0.0
        for j in lo:hi
            s += original[j]
        end
        e.protocol.d_logweight[k] = s / (hi - lo + 1)
    end

    _integrate!(e)
    return nothing
end

_no_slopes(p::AbstractProtocol, verb::AbstractString) = throw(ArgumentError(
    "$verb corrects the slopes between adjacent bins, which only Multicanonical keeps; " *
    "$(nameof(typeof(p))) learns the weight bin by bin."))
_extend!(p::AbstractProtocol, ::AdaptiveLogWeight, ::Symbol; kwargs...) = _no_slopes(p, "extend!")
_smooth!(p::AbstractProtocol, ::AdaptiveLogWeight, ::Tuple{Real,Real}; kwargs...) =
    _no_slopes(p, "smooth!")
_integrate!(p::AbstractProtocol, ::AdaptiveLogWeight) = _no_slopes(p, "integration")

_adapt!(p::AbstractProtocol, ::AdaptiveLogWeight; kwargs...) = throw(ArgumentError(
    "$(nameof(typeof(p))) has no iteration boundary, so adapt! has nothing to act on: its gain " *
    "adapts continuously. Read it with gain(lw)."))

function _adapt!(::Multicanonical, e::AdaptiveLogWeight; mode::Symbol = :simple)
    if mode === :simple
        _adapt_simple!(e)
    elseif mode === :recursive
        _adapt_recursive!(e)
    else
        throw(ArgumentError("unsupported mode=$(mode), use :simple or :recursive"))
    end
    return nothing
end

function _adapt_simple!(e::AdaptiveLogWeight)
    @inbounds for idx in eachindex(values(histogram(e)))
        h = values(histogram(e))[idx]
        logh = h > 0 ? log(h) : 0.0
        values(e)[idx] -= logh
    end
    _differentiate!(e)
end

function _adapt_recursive!(e::AdaptiveLogWeight)
    n = length(values(e))
    n >= 2 || return

    log_w    = values(e)
    d_lw     = e.protocol.d_logweight
    log_cumw = e.protocol.log_cumweight
    hist     = values(histogram(e))

    @inbounds for k in 1:n-1
        hist[k] > 0 && hist[k+1] > 0 || continue

        log_h_lo = log(hist[k])
        log_h_hi = log(hist[k+1])

        # new estimate: correct histogram for actual sampling weights
        #   g(E) ∝ H(E) / W(E), so d_lw_est = log(W[k+1]/H[k+1]) - log(W[k]/H[k])
        d_lw_est = (log_w[k+1] - log_h_hi) - (log_w[k] - log_h_lo)

        # statistical weight of this estimate: w = H_lo * H_hi / (H_lo + H_hi)
        log_w_new = log_h_lo + log_h_hi - log_sum(log_h_lo, log_h_hi)

        # precision-weighted average: d_lw = (w_old * d_lw_old + w_new * d_lw_est) / w_total
        log_w_old   = log_cumw[k]
        log_w_total = log_w_old == -Inf ? log_w_new : log_sum(log_w_old, log_w_new)
        log_cumw[k] = log_w_total

        if log_w_old == -Inf
            d_lw[k] = d_lw_est
        else
            d_lw[k] = exp(log_w_old - log_w_total) * d_lw[k] +
                       exp(log_w_new - log_w_total) * d_lw_est
        end
    end

    _integrate!(e)
end

@inline _differentiate!(e::AdaptiveLogWeight) = _differentiate!(e.protocol, e)
@inline _differentiate!(::AbstractProtocol, ::AdaptiveLogWeight) = nothing
function _differentiate!(::Multicanonical, e::AdaptiveLogWeight)
    log_w = values(e)
    @inbounds for k in 1:length(e.protocol.d_logweight)
        e.protocol.d_logweight[k] = log_w[k+1] - log_w[k]
    end
    return nothing
end

@inline _integrate!(e::AdaptiveLogWeight) = _integrate!(e.protocol, e)

function _integrate!(::Multicanonical, e::AdaptiveLogWeight)
    log_w = values(e)
    d_lw = e.protocol.d_logweight
    n_dlw = length(d_lw)

    @inbounds for k in 1:n_dlw
        log_w[k+1] = log_w[k] + d_lw[k]
    end
    return nothing
end

function _adapt!(p::WangLandau, e::AdaptiveLogWeight;
                 gain_factor::Real = p.power, rebase::Bool = true)
    p.logf *= gain_factor
    seen = sampled(e)
    if rebase && any(seen)
        w = values(e)
        w[seen] .-= minimum(w[seen])
    end
    return nothing
end
