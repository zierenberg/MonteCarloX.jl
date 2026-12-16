"""
    AdaptiveLogWeight([obs,] logweight, histogram, protocol)

Instead of specified up front, the `logweight` (a [`BinnedObject`](@ref) over the observable `obs`) is learned from the run's own statistics recorded in `histogram` (a second [`BinnedObject`](@ref) over the same bins) under a certain `protocol` -- [`Multicanonical`](@ref), [`WangLandau`](@ref) or [`SAMC`](@ref), the learning rule that decides what a visit does and what an iteration boundary means.
The physics names -- [`MulticanonicalEnsemble`](@ref), [`WangLandauEnsemble`](@ref), [`SAMCEnsemble`](@ref) -- are constructors over this one type, so switching scheme never changes the sampler.

[`record!`](@ref) takes one accepted visit; [`adapt!`](@ref) (multicanonical) or
[`adapt!`](@ref) (Wang-Landau) acts at an iteration boundary; [`reset!`](@ref) clears the
statistics and keeps the learned table.
"""
mutable struct AdaptiveLogWeight{
    name,
    BO<:BinnedObject,
    HBO<:BinnedObject,
    P<:AbstractProtocol,
} <: AbstractBinnedLogWeight
    logweight    :: BO
    histogram     :: HBO
    sampled       :: BitArray
    protocol      :: P
end

function AdaptiveLogWeight(obs::Symbol, logweight::BO, histogram::HBO,
                           protocol::P) where {BO<:BinnedObject,HBO<:BinnedObject,P<:AbstractProtocol}
    _assert_same_domain(logweight, histogram)
    sampled = values(histogram) .> 0
    lw = AdaptiveLogWeight{obs,BO,HBO,P}(logweight, histogram, sampled, protocol)
    protocol isa Multicanonical && _differentiate!(lw)
    return lw
end
AdaptiveLogWeight(logweight::BinnedObject, histogram::BinnedObject, protocol::AbstractProtocol) =
    AdaptiveLogWeight(DEFAULT_OBSERVABLE, logweight, histogram, protocol)

@inline observable(::AdaptiveLogWeight{name}) where {name} = name
@inline isadaptive(::AdaptiveLogWeight) = true
@inline logweight(lw::AdaptiveLogWeight, x) = lw.logweight(x)
@inline histogram(lw::AdaptiveLogWeight) = lw.histogram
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
    sampled(lw) -> BitArray

Mask over bins sampled in the current or any previous iteration.
"""
sampled(lw::AdaptiveLogWeight) = lw.sampled .| (values(lw.histogram) .> 0)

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
([`indomain`](@ref)) -- so a bin the model forbids by a `-Inf` weight is not held against the
run, while an allowed bin it never reached is.

```julia
flatness(lw; criterion = :mean_over_min) <= 1.2 && break       # the convergence check
flatness(lw, -2L^2:0)                                          # the low-energy half only
```
"""
flatness(lw::AdaptiveLogWeight; kwargs...) =
    flatness(view(values(histogram(lw)), indomain(lw)); kwargs...)

function flatness(lw::AdaptiveLogWeight, window; kwargs...)
    lo, hi = _window(window)
    cs = centers(lw)
    selected = indomain(lw) .& (lo .<= cs) .& (cs .<= hi)
    any(selected) || throw(ArgumentError(
        "no bin the target allows lies in [$lo, $hi]"))
    return flatness(view(values(histogram(lw)), selected); kwargs...)
end

#### Recording and adapting ####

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

@inline function _update_sampled!(lw::AdaptiveLogWeight)
    lw.sampled .|= values(lw.histogram) .> 0
    return nothing
end

"""
    reset!(lw::AdaptiveLogWeight)

Clear the recorded statistics and keep the learned log-weight -- the multicanonical iteration
boundary. Bins reached so far stay marked, so [`sampled`](@ref) spans every iteration while
[`flatness`](@ref) measures only the current one.
"""
function reset!(lw::AdaptiveLogWeight)
    _update_sampled!(lw)
    empty!(lw.histogram)
    return nothing
end

"""
    merge_statistics!(lw, other)

Pool `other`'s recorded statistics into `lw`: the counts add, and the sampled mask takes the
union, so a bin either run reached counts as reached. Both must span the same domain. `other` is
left untouched, and so are the learned log-weights on both sides -- only the statistics merge,
which is what members that sampled the same weights independently need before an [`adapt!`](@ref).
"""
function merge_statistics!(lw::AdaptiveLogWeight, other::AdaptiveLogWeight)
    _assert_same_domain(lw.histogram, other.histogram)
    values(lw.histogram) .+= values(other.histogram)
    lw.sampled .|= other.sampled
    return lw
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
    if direction === :low
        idx_anchor = clamp(searchsortedlast(cs, Float64(anchor)), 1, n)
        idx_limit  = isnan(limit) ? 1 : clamp(searchsortedfirst(cs, Float64(limit)), 1, n)
        # d_logweight indices for transitions within [idx_limit, idx_anchor)
        k_first = max(idx_limit, 1)
        k_last  = idx_anchor - 1
    elseif direction === :high
        idx_anchor = clamp(searchsortedfirst(cs, Float64(anchor)), 1, n)
        idx_limit  = isnan(limit) ? n : clamp(searchsortedlast(cs, Float64(limit)), 1, n)
        # d_logweight indices for transitions within [idx_anchor, idx_limit)
        k_first = idx_anchor
        k_last  = idx_limit - 1
    else
        throw(ArgumentError("direction must be :low or :high, got :$(direction)"))
    end

    k_first <= k_last || return nothing

    # Set d_logweight[k] = slope * dx for each transition in range
    log_w = values(e)
    @inbounds for k in k_first:k_last
        dx = cs[k+1] - cs[k]
        e.protocol.d_logweight[k] = slope * dx
    end

    # Local integration from anchor to preserve anchor value.
    # For :low, integrate backward from anchor; for :high, integrate forward.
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

#### Protocols ####

_no_slopes(p::AbstractProtocol, verb::AbstractString) = throw(ArgumentError(
    "$verb corrects the slopes between adjacent bins, which only Multicanonical keeps; " *
    "$(nameof(typeof(p))) learns the weight bin by bin."))
_extend!(p::AbstractProtocol, ::AdaptiveLogWeight, ::Symbol; kwargs...) = _no_slopes(p, "extend!")
_smooth!(p::AbstractProtocol, ::AdaptiveLogWeight, ::Tuple{Real,Real}; kwargs...) = _no_slopes(p, "smooth!")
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
    _update_sampled!(e)
    seen = sampled(e)
    if rebase && any(seen)
        w = values(e)
        w[seen] .-= minimum(w[seen])
    end
    return nothing
end
