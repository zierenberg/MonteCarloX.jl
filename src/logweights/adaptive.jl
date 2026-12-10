#### Adaptive log-weights ####
#
# A log-weight that is learned from the simulation's own statistics, rather than given. Three
# parts, matching the three things that vary across the flat-histogram family:
#
#     table     the weights themselves (a BinnedLogWeight)
#     stats     what is recorded      (src/logweights/statistics.jl)
#     protocol  how stats become weights (src/logweights/protocols.jl)
#
# `AdaptiveStep` tunes a proposal width from acceptance feedback; this tunes a weight table from
# visit feedback. The physics names — MulticanonicalEnsemble, WangLandauEnsemble, SAMCEnsemble —
# are constructors over this one type (src/ensembles/physics.jl).

"""
    AdaptiveLogWeight(table, stats, protocol; warn_overwrite=true)

A log-weight learned from the run's own statistics instead of given up front. Three parts, one
per thing that varies across the flat-histogram family: the weight `table` (a
[`BinnedLogWeight`](@ref)), the `stats` it records, and the `protocol` that turns statistics
into weights. The physics names -- [`MulticanonicalEnsemble`](@ref),
[`WangLandauEnsemble`](@ref), [`SAMCEnsemble`](@ref) -- are constructors over this one type, so
switching scheme never changes the sampler.

[`record!`](@ref) takes one accepted visit; [`update_logweight!`](@ref) (multicanonical) or
[`update_gain!`](@ref) (Wang-Landau) acts at an iteration boundary; [`reset!`](@ref) clears the
statistics and keeps the learned table.
"""
mutable struct AdaptiveLogWeight{name,BO<:BinnedObject,S<:AbstractStatistics,P<:AbstractProtocol} <: AbstractLogWeight
    table          :: BinnedLogWeight{name,BO}
    stats          :: S
    protocol       :: P
    warn_overwrite :: Bool
end

function AdaptiveLogWeight(table::BinnedLogWeight{name,BO}, stats::AbstractStatistics,
                           protocol::AbstractProtocol; warn_overwrite::Bool = true) where {name,BO}
    _assert_same_domain(table.table, histogram(stats))
    lw = AdaptiveLogWeight{name,BO,typeof(stats),typeof(protocol)}(table, stats, protocol, warn_overwrite)
    protocol isa Multicanonical && _differentiate!(lw)
    return lw
end

@inline obsname(::AdaptiveLogWeight{name}) where {name} = name
@inline records(::AdaptiveLogWeight) = true
@inline logweight(lw::AdaptiveLogWeight, x) = logweight(lw.table, x)

#### the weight table ####

"""
    table(lw) -> BinnedObject

The weight table itself. Deep-copy it to freeze a learned weight for a production run:
`BinnedLogWeight(deepcopy(table(lw)))` no longer records.
"""
@inline table(lw::AdaptiveLogWeight) = table(lw.table)
@inline Base.getindex(lw::AdaptiveLogWeight, x) = lw.table[x]
@inline Base.setindex!(lw::AdaptiveLogWeight, v, x) = (lw.table[x] = v)
@inline get_values(lw::AdaptiveLogWeight) = get_values(lw.table)
@inline get_centers(lw::AdaptiveLogWeight, dim::Int = 1) = get_centers(lw.table, dim)
@inline get_edges(lw::AdaptiveLogWeight, dim::Int = 1) = get_edges(lw.table, dim)
@inline support(lw::AdaptiveLogWeight, dim::Int = 1) = support(lw.table, dim)
@inline set!(lw::AdaptiveLogWeight, args...; kwargs...) = set_logweight!(lw, args...; kwargs...)

#### the recorded statistics ####

"""
    statistics(lw) -> AbstractStatistics

What the log-weight records -- a [`VisitHistogram`](@ref), say. Reached directly to share or
pre-seed a buffer; the usual accessors are [`MonteCarloX.histogram`](@ref) and
[`MonteCarloX.visited`](@ref).
"""
@inline statistics(lw::AdaptiveLogWeight) = lw.stats
@inline histogram(lw::AdaptiveLogWeight) = histogram(lw.stats)
@inline visited(lw::AdaptiveLogWeight) = visited(lw.stats)
@inline visited_range(lw::AdaptiveLogWeight) = visited_range(lw.stats)
@inline merge_statistics!(dst::AdaptiveLogWeight, src::AdaptiveLogWeight) =
    (merge_statistics!(dst.stats, src.stats); dst)

# One accepted visit: record it, then let the protocol touch the table (Wang-Landau and SAMC
# decrement the visited bin; multicanonical waits for the iteration boundary).
@inline function record!(lw::AdaptiveLogWeight, x)
    record!(lw.stats, x)
    onvisit!(lw.protocol, lw.table, x)
    return nothing
end

reset!(lw::AdaptiveLogWeight) = reset!(lw.stats)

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
@inline update_gain!(lw::AdaptiveLogWeight; kwargs...) = _update_gain!(lw.protocol, lw; kwargs...)

#### d_logweight ↔ logweight synchronization ####

# Derive d_logweight from current logweight values: d_logweight[k] = W[k+1] - W[k]
@inline _differentiate!(e::AdaptiveLogWeight) = _differentiate!(e.protocol, e)
@inline _differentiate!(::AbstractProtocol, ::AdaptiveLogWeight) = nothing

function _differentiate!(::Multicanonical, e::AdaptiveLogWeight)
    log_w = get_values(e)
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
    log_w = get_values(e)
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
    set_logweight!(ens::AdaptiveLogWeight, args...)

Set logweight values and synchronize `d_logweight` for multicanonical weights.
Accepts the same arguments as `set!(::BinnedObject, ...)`.
`set_logweight!(ens, f)` applies `f` to every bin center.
"""
function set_logweight!(ens::AdaptiveLogWeight, args...; kwargs...)
    set!(ens.table, args...; kwargs...)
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
    update_logweight!(e::AdaptiveLogWeight; mode=:simple)

Update logweights from the current histogram.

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
update_logweight!(lw::AdaptiveLogWeight; kwargs...) = _update!(lw.protocol, lw; kwargs...)

function _update!(p::Multicanonical, e::AdaptiveLogWeight; mode::Symbol = p.mode)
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
# A protocol answers to exactly one boundary verb, or to none: it opts in by defining `_update!`
# (reshape the table from the recorded statistics) or `_update_gain!` (shrink the gain), and
# declares which with `boundary_verb`. The two fallbacks below turn the other verb into a
# message naming the right one, so a new protocol gets that for free -- and so that no verb is
# ever a silent no-op.

"""
    boundary_verb(protocol) -> String or nothing

The call that acts on an iteration boundary for this protocol, or `nothing` when it has no
boundary (SAMC: the gain decays on its own schedule). Declared by every protocol; read only to
build the error when the other verb is called.
"""
boundary_verb(::AbstractProtocol) = nothing
boundary_verb(::Multicanonical) = "update_logweight!(lw; mode = :simple | :recursive)"
boundary_verb(::WangLandau) = "update_gain!(lw)"

function _wrong_verb(p::AbstractProtocol, called::AbstractString)
    right = boundary_verb(p)
    name = nameof(typeof(p))
    throw(ArgumentError(right === nothing ?
        "$name has no iteration boundary, so $called has nothing to act on: its gain decays on " *
        "its own schedule. Read it with gain(lw)." :
        "$name does not answer to $called; on an iteration boundary it takes $right."))
end

_update!(p::AbstractProtocol, ::AdaptiveLogWeight; kwargs...) = _wrong_verb(p, "update_logweight!")
_update_gain!(p::AbstractProtocol, ::AdaptiveLogWeight; kwargs...) = _wrong_verb(p, "update_gain!")

function _update_gain!(p::WangLandau, e::AdaptiveLogWeight; power::Real = p.power, rebase::Bool = p.rebase)
    p.logf *= power
    mark_visited!(e.stats)
    seen = visited(e)
    if rebase && any(seen)
        w = get_values(e)
        w[seen] .-= minimum(w[seen])
    end
    return p.logf
end

function _update_simple!(e::AdaptiveLogWeight)
    @inbounds for idx in eachindex(get_values(histogram(e)))
        h = get_values(histogram(e))[idx]
        logh = h > 0 ? log(h) : 0.0
        get_values(e)[idx] -= logh
    end
    _differentiate!(e)
end

# Multicanonical recursion (Berg, J. Stat. Phys. 82, 323, 1996;
# Janke, Physica A 254, 164, 1998;
# Zierenberg, Dissertation, Universität Leipzig, 2016, §5.4.2).
function _update_recursive!(e::AdaptiveLogWeight)
    n = length(get_values(e))
    n >= 2 || return

    log_w    = get_values(e)
    d_lw     = e.protocol.d_logweight
    log_cumw = e.protocol.log_cumweight
    hist     = get_values(histogram(e))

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

Extend logweights by setting a constant d_logweight (slope) from `anchor`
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
    cs = get_centers(e.table, 1)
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
    log_w = get_values(e)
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
    cs = get_centers(e.table, 1)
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
