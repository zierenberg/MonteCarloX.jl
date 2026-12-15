"""
    Roundtrips(x_min, x_max)

Track completed round trips of a scalar between two boundaries.
A round trip is completed when the value reaches one boundary and
subsequently reaches the other.

Useful for monitoring convergence of multicanonical, Wang-Landau, or
parallel tempering simulations.

# Example
```julia
rt = Roundtrips(-100.0, 0.0)
for step in 1:N
    spin_flip!(sys, sampler)
    record!(rt, energy(sys))
end
rt.count  # completed round trips
```
"""
mutable struct Roundtrips
    x_min::Float64
    x_max::Float64
    at_boundary::Int  # 0=neither, -1=was at min, +1=was at max
    count::Int
end

function Roundtrips(x_min::Real, x_max::Real)
    x_min < x_max || throw(ArgumentError("x_min must be less than x_max"))
    Roundtrips(Float64(x_min), Float64(x_max), 0, 0)
end

"""
    record!(rt::Roundtrips, x)

Update the round-trip counter with the current value `x`.
Increments `rt.count` when a round trip is completed.
"""
function record!(rt::Roundtrips, x::Real)
    if x <= rt.x_min
        if rt.at_boundary == 1
            rt.count += 1
        end
        rt.at_boundary = -1
    elseif x >= rt.x_max
        if rt.at_boundary == -1
            rt.count += 1
        end
        rt.at_boundary = 1
    end
    return nothing
end

function reset!(rt::Roundtrips)
    rt.at_boundary = 0
    rt.count = 0
    return nothing
end

# ── Histogram flatness ─────────────────────────────────────────────────────────

@inline _window(w::AbstractRange) = (first(w), last(w))
@inline _window(w::Tuple{Real,Real}) = w
_window(w) = throw(ArgumentError(
    "a flatness domain is a range (`min:max`) or a pair `(min, max)`; got $(typeof(w)). " *
    "For expected bins that are not an interval, index the counts: flatness(Histogram(x).weights[m])"))

"""
    flatness(counts::AbstractArray; criterion=:max_over_mean)
    flatness(histogram::BinnedObject[, window]; criterion=:max_over_mean)

Flatness ratio of the counts, `>= 1`, with `1` perfectly flat. `Inf` when nothing was sampled.
A `window` -- a range `min:max` or a `(min, max)` pair -- measures part of the coordinate only.

**An empty bin counts.** It is a bin the walker has not reached, so it makes the histogram
unflat -- infinitely so under `:mean_over_min`, where the minimum is zero. That is what the
measure is for: a histogram covering three bins of thirty is not flat, it is unfinished.

Which bins are *expected* is the caller's to say, since only the model knows. Give a coordinate
domain, or index the counts yourself when the expected bins are not an interval -- a spectrum
with unreachable energies, say:

```julia
flatness(Histogram(sampler).weights[isfinite.(values(exact))])
```

# Criteria
- `:max_over_mean` — `max(h) / mean(h)`; a hole lowers the mean, so the ratio grows with the
  fraction of empty bins
- `:mean_over_min` — `mean(h) / min(h)`; one empty bin gives `Inf`, so convergence requires every
  expected bin to be reached
"""
flatness(histogram::BinnedObject; kwargs...) = flatness(values(histogram); kwargs...)

function flatness(histogram::BinnedObject, window; criterion::Symbol=:max_over_mean)
    x_min, x_max = _window(window)
    cs = centers(histogram, 1)
    n = length(cs)
    idx_left = clamp(searchsortedfirst(cs, x_min), 1, n)
    idx_right = clamp(searchsortedlast(cs, x_max), 1, n)
    idx_left <= idx_right || throw(ArgumentError("range does not overlap any bin centers"))
    return flatness(view(histogram.values, idx_left:idx_right); criterion)
end

function flatness(counts::AbstractArray; criterion::Symbol=:max_over_mean)
    isempty(counts) && throw(ArgumentError("no bins to measure"))
    total = sum(counts)
    total > 0 || return Inf                      # nothing sampled yet: maximally unflat
    average = total / length(counts)
    if criterion === :max_over_mean
        return maximum(counts) / average
    elseif criterion === :mean_over_min
        lo = minimum(counts)
        return lo > 0 ? average / lo : Inf       # a bin never reached
    else
        throw(ArgumentError("unsupported criterion=$(criterion), use :max_over_mean or :mean_over_min"))
    end
end