"""
    AdaptiveLogWeight(logweight, histogram, protocol; warn_overwrite=true)

A log-weight learned from the run's own statistics instead of given up front. Three parts, one
per thing that varies across the flat-histogram family: the `logweight` (a
[`BinnedLogWeight`](@ref)), the `histogram` it records, and the `protocol` that turns them
into weights. The physics names -- [`MulticanonicalEnsemble`](@ref),
[`WangLandauEnsemble`](@ref), [`SAMCEnsemble`](@ref) -- are constructors over this one type, so
switching scheme never changes the sampler.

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
    warn_overwrite :: Bool
end

function AdaptiveLogWeight(binned_lw::BinnedLogWeight{name,BO}, histogram::HBO,
                           protocol::P; warn_overwrite::Bool = true) where {name,BO,HBO<:BinnedObject,P<:AbstractProtocol}
    logweight = binned_lw.logweight
    _assert_same_domain(logweight, histogram)
    sampled = values(histogram) .> 0
    lw = AdaptiveLogWeight{name,BO,HBO,P}(logweight, histogram, sampled, protocol, warn_overwrite)
    protocol isa Multicanonical && _differentiate!(lw)
    return lw
end

@inline obsname(::AdaptiveLogWeight{name}) where {name} = name
@inline isadaptive(::AdaptiveLogWeight) = true
@inline logweight(lw::AdaptiveLogWeight, x) = lw.logweight(x)

"""
    BinnedLogWeight(lw::AdaptiveLogWeight)

Freeze an adaptive log-weight as a fixed binned term. The bins and values are deep-copied, so
later learning of `lw` cannot change the returned log-weight.
"""
BinnedLogWeight(lw::AdaptiveLogWeight) =
    BinnedLogWeight(obsname(lw), deepcopy(lw.logweight))

#### the log-weight values ####

@inline _binned_object(lw::AdaptiveLogWeight) = lw.logweight

#### the recorded histogram ####

@inline histogram(lw::AdaptiveLogWeight) = lw.histogram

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

This is the exported route to the counts: a function named `histogram` would collide with
`Plots.histogram` for anyone who plots, which is everyone who uses this package.
"""
function StatsBase.Histogram(lw::AdaptiveLogWeight)
    counts = histogram(lw)
    table_values = values(counts)
    edges_per_dim = ntuple(d -> bin_edges(counts, d), ndims(table_values))
    return StatsBase.Histogram(edges_per_dim, table_values, :left, false)
end

#### The domain the target allows ####
#
# `domain` is the interval the table covers -- every bin, whatever its weight. What the target
# actually permits is narrower: a bin at `-Inf` carries no weight, so the walker can never be
# there and no amount of sampling will fill it. That is one declaration, in the weight, which
# both the sampler and every diagnostic then honour -- rather than a mask the caller has to
# remember to pass.

"""
    indomain(lw) -> BitArray
    indomain(sampler[, obs]) -> BitArray

Mask over bins, `true` where the target allows the bin -- that is, where its log-weight is
finite. A spin model whose spectrum has gaps (no state has `E = 2L^2 - 4`) says so by setting
those bins to `-Inf`, and they then drop out of [`flatness`](@ref) and of anything else that
asks what was expected.

This is what to index with when reading the counts out, since centres and counts must be
indexed together:

```julia
m = indomain(sampler)
lw = logweight(sampler)
plot(centers(lw)[indomain(lw)], Histogram(sampler).weights[indomain(lw)])
```

Not to be confused with [`sampled`](@ref), which says where the walker *has been*; this says
where it is *allowed*.
"""
#### Flatness ####

# `(lo, hi)` from whatever the caller used to say "this part of the coordinate": a range, so
# `flatness(lw, -2L^2:2L^2)` reads like the spectrum it names, or the storage `domain`
# already returns, so the two compose.
@inline _window(w::AbstractRange) = (first(w), last(w))
@inline _window(w::Tuple{Real,Real}) = w
_window(w) = throw(ArgumentError(
    "a flatness domain is a range (`min:max`) or a pair `(min, max)`; got $(typeof(w)). " *
    "For expected bins that are not an interval, index the counts: flatness(Histogram(x).weights[m])"))

"""
    flatness(lw[, window]; criterion = :max_over_mean)

How flat the recorded counts are, `>= 1`, with `1` perfectly flat. Measured over the bins the
target allows ([`indomain`](@ref)), so a bin the model forbids is not held against the run --
but **an empty bin that is allowed counts**: under `:mean_over_min` one unreached bin gives
`Inf`, so convergence means every expected bin has been reached, not merely that the reached
ones are even.

Pass a `window` -- a range `min:max` or a `(min, max)` pair -- to measure part of the
coordinate instead:

```julia
flatness(lw; criterion = :mean_over_min) <= 1.2 && break       # the convergence check
flatness(lw, -2L^2:0)                                          # the low-energy half only
```

When the expected bins are not an interval -- a spectrum with unreachable energies -- say so in
the weight by setting those bins to `-Inf`, and they drop out here on their own. Failing that,
index the counts yourself and measure those: `flatness(Histogram(sampler).weights[mask])`.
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
function merge_statistics!(dst::AdaptiveLogWeight, src::AdaptiveLogWeight)
    _assert_same_domain(dst.histogram, src.histogram)
    values(dst.histogram) .+= values(src.histogram)
    dst.sampled .|= src.sampled
    return dst
end

# One accepted visit: record it, then let the protocol touch the table (Wang-Landau and SAMC
# decrement the sampled bin; multicanonical waits for the iteration boundary).
@inline function record!(lw::AdaptiveLogWeight, x)
    _update_bin!(v -> v + one(eltype(values(lw.histogram))), lw.histogram, x)
    onvisit!(lw.protocol, lw.logweight, x)
    return nothing
end

@inline function mark_sampled!(lw::AdaptiveLogWeight)
    lw.sampled .|= values(lw.histogram) .> 0
    return nothing
end

function reset!(lw::AdaptiveLogWeight)
    mark_sampled!(lw)
    empty!(lw.histogram)
    return nothing
end

#### the protocol ####

"""
    protocol(lw) -> AbstractProtocol

The learning rule: [`Multicanonical`](@ref), [`WangLandau`](@ref) or [`SAMC`](@ref). It decides
what happens on a visit and what an iteration boundary means.
"""
@inline protocol(lw::AdaptiveLogWeight) = lw.protocol

"""
    d_logweight(lw)

Per-transition weight differences `W[k+1] - W[k]` that the multicanonical recursion accumulates.
"""
@inline d_logweight(lw::AdaptiveLogWeight) = lw.protocol.d_logweight

"""
    log_cumweight(lw)

Cumulative statistical weight behind each entry of [`d_logweight`](@ref).
"""
@inline log_cumweight(lw::AdaptiveLogWeight) = lw.protocol.log_cumweight
@inline gain(lw::AdaptiveLogWeight) = gain(lw.protocol)
@inline set_gain!(lw::AdaptiveLogWeight, value::Real) =
    (set_gain!(lw.protocol, value); lw)
@inline function adapt!(lw::AdaptiveLogWeight; kwargs...)
    _adapt!(lw.protocol, lw; kwargs...)
    return nothing
end

#### d_logweight ↔ logweight synchronization ####

# Derive d_logweight from current logweight values: d_logweight[k] = W[k+1] - W[k]
@inline _differentiate!(e::AdaptiveLogWeight) = _differentiate!(e.protocol, e)
@inline _differentiate!(::AbstractProtocol, ::AdaptiveLogWeight) = nothing

function _differentiate!(::Multicanonical, e::AdaptiveLogWeight)
    log_w = values(e)
    @inbounds for k in 1:length(e.protocol.d_logweight)
        e.protocol.d_logweight[k] = log_w[k+1] - log_w[k]
    end
    return nothing
end

# Rebuild logweight from d_logweight, preserving W[1]: W[k+1] = W[k] + d_logweight[k].
# When `smooth_window > 0`, a moving-average filter is applied to a temporary copy
# of d_logweight before integration. This smooths the logweight used for sampling
# while preserving the raw statistical d_logweight values.
function _integrate!(e::AdaptiveLogWeight)
    log_w = values(e)
    d_lw = e.protocol.d_logweight
    n_dlw = length(d_lw)

    if e.protocol.smooth_window > 1 && n_dlw > 0
        hw = div(e.protocol.smooth_window, 2)
        @inbounds for k in 1:n_dlw
            lo = max(k - hw, 1)
            hi = min(k + hw, n_dlw)
            s = 0.0
            for j in lo:hi
                s += d_lw[j]
            end
            log_w[k+1] = log_w[k] + s / (hi - lo + 1)
        end
    else
        @inbounds for k in 1:n_dlw
            log_w[k+1] = log_w[k] + d_lw[k]
        end
    end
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

# Emit a warning when overwriting d_logweight in regions where the recursive
# update has accumulated precision (i.e. the estimate was data-driven).
function _warn_overwrite_overwrite(e::AdaptiveLogWeight, idx_range)
    e.warn_overwrite || return nothing
    @inbounds for k in idx_range
        if 1 <= k <= length(e.protocol.log_cumweight) && e.protocol.log_cumweight[k] > -Inf
            @warn "Overwriting d_logweight where recursive precision has been accumulated. " *
                  "This discards converged weight estimates."
            return nothing
        end
    end
    return nothing
end

#### Weight update ####

"""
    adapt!(e::AdaptiveLogWeight; mode=:simple)

Update logweight from the current histogram.

# Modes
- `:simple` — trivial update: `\\log W_k = \\log\\frac{W_k}{H_k}` (Berg & Neuhaus, 1992).
- `:recursive` — precision-weighted recursive update of `d_logweight`
  (Berg, J. Stat. Phys. 82, 323, 1996; Janke, Physica A 254, 164, 1998;
  Zierenberg, Dissertation, Universität Leipzig, 2016, §5.4.2).

  For each local log-weight slope (weight-ratio) between adjacent bins with ``H_k > 0`` and
  ``H_{k+1} > 0``:

  1. **Estimate** the new logweight gradient analogous to the simple update:
     ```math
     \\Delta_k^{\\mathrm{est}} = \\log\\frac{W_{k+1}}{H_{k+1}} - \\log\\frac{W_k}{H_k}
     ```
  2. **Weight** this estimate with the harmonic mean of adjacent bin counts:
     ```math
     w_k = \\frac{H_k \\, H_{k+1}}{H_k + H_{k+1}}
     ```
  3. **Add** to the cumulative estimate via a weighted average:
     ```math
     \\Delta_k^{\\mathrm{new}} = \\frac{w_k^{\\mathrm{old}} \\, \\Delta_k^{\\mathrm{old}} + w_k \\, \\Delta_k^{\\mathrm{est}}}{w_k^{\\mathrm{old}} + w_k}
     ```

  The cumulative weight ``w_k^{\\mathrm{old}} + w_k`` is stored in
  `log_cumweight[k]` (in log-space) and grows across iterations.

  When `smooth_window > 0`, the actual sampling ``logweight`` may differ
  from the raw `d_logweight` because `_integrate!` applies smoothing.
  The estimate ``\\Delta_k^{\\mathrm{est}}`` uses the actual ``logweight`` to
  correctly account for this.
"""
function _adapt!(p::Multicanonical, e::AdaptiveLogWeight; mode::Symbol = p.mode)
    if mode === :simple
        _update_simple!(e)
    elseif mode === :recursive
        _update_recursive!(e)
    else
        throw(ArgumentError("unsupported mode=$(mode), use :simple or :recursive"))
    end
    return nothing
end

#### The iteration boundary ####
#
# A protocol opts into iteration-boundary adaptation by defining `_adapt!`, or has no boundary
# operation when adaptation is continuous (SAMC). `boundary_verb` describes the public call in
# protocol-specific errors.

"""
    boundary_verb(protocol) -> String or nothing

The call that acts on an iteration boundary for this protocol, or `nothing` when it has no
boundary (SAMC: the gain decays on its own schedule). Declared by every protocol; read only to
build the error when the other verb is called.
"""
boundary_verb(::AbstractProtocol) = nothing
boundary_verb(::Multicanonical) = "adapt!(lw; mode = :simple | :recursive)"
boundary_verb(::WangLandau) = "adapt!(lw; gain_factor, rebase)"

function _wrong_verb(p::AbstractProtocol, called::AbstractString)
    right = boundary_verb(p)
    name = nameof(typeof(p))
    throw(ArgumentError(right === nothing ?
        "$name has no iteration boundary, so $called has nothing to act on: its gain adapts " *
        "continuously. Read it with gain(lw)." :
        "$name adapts at an iteration boundary with $right."))
end

_adapt!(p::AbstractProtocol, ::AdaptiveLogWeight; kwargs...) =
    _wrong_verb(p, "adapt!")

function _adapt!(p::WangLandau, e::AdaptiveLogWeight;
                 gain_factor::Real = p.power, rebase::Bool = p.rebase)
    p.logf *= gain_factor
    mark_sampled!(e)
    seen = sampled(e)
    if rebase && any(seen)
        w = values(e)
        w[seen] .-= minimum(w[seen])
    end
    return nothing
end

function _update_simple!(e::AdaptiveLogWeight)
    @inbounds for idx in eachindex(values(histogram(e)))
        h = values(histogram(e))[idx]
        logh = h > 0 ? log(h) : 0.0
        values(e)[idx] -= logh
    end
    _differentiate!(e)
end

# Multicanonical recursion (Berg, J. Stat. Phys. 82, 323, 1996;
# Janke, Physica A 254, 164, 1998;
# Zierenberg, Dissertation, Universität Leipzig, 2016, §5.4.2).
function _update_recursive!(e::AdaptiveLogWeight)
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

#### Weight correction helpers ####

"""
    extend!(e::AdaptiveLogWeight, direction::Symbol; anchor::Real, slope::Real, limit::Real=NaN)

Extend logweight by setting a constant d_logweight (slope) from `anchor`
toward the domain boundary (or up to `limit`).

- `direction = :low`  — fill from `limit` (or domain start) up to `anchor`
- `direction = :high` — fill from `anchor` to `limit` (or domain end)

The `slope` is the gradient of logweight: `dW/dx = slope`, so
`d_logweight[k] = slope * dx` for each transition in the range.

Common slopes:
- Boltzmann extension: `slope = -β`
- From neighbors: `slope = (logweight(b) - logweight(a)) / (b - a)`
"""
function extend!(e::AdaptiveLogWeight, direction::Symbol; anchor::Real, slope::Real, limit::Real=NaN)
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

    _warn_overwrite_overwrite(e, k_first:k_last)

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

Apply a rectangular (moving-average) filter of width `window` to the
d_logweight values in `[x_range[1], x_range[2]]`.

This modifies the raw d_logweight values directly. For non-destructive
smoothing applied only to the logweight (preserving raw d_logweight),
set `smooth_window` on the ensemble instead.
"""
function smooth!(e::AdaptiveLogWeight, x_range::Tuple{Real,Real}; window::Int=3)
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

    _warn_overwrite_overwrite(e, k_left:k_right)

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
