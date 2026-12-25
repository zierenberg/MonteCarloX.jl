"""
    Roundtrips(x_min, x_max)

Count round trips of a scalar between two boundaries: one completes when the value reaches a
boundary having last reached the other. Round trips measure whether a multicanonical,
Wang-Landau or parallel-tempering run actually traverses its range, which [`flatness`](@ref)
alone cannot show.

```julia
rt = Roundtrips(-100.0, 0.0)
for step in 1:N
    spin_flip!(sys, sampler)
    record!(rt, energy(sys))
end
rt.count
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

Feed the current value to the counter, incrementing `rt.count` on a completed round trip.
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

"""
    reset!(rt::Roundtrips)

Clear the round-trip count and the boundary last reached.
"""
function reset!(rt::Roundtrips)
    rt.at_boundary = 0
    rt.count = 0
    return rt
end

#### Histogram flatness ####

@inline _window(w::AbstractRange) = (first(w), last(w))
@inline _window(w::Tuple{Real,Real}) = w
_window(w) = throw(ArgumentError(
    "a flatness domain is a range (`min:max`) or a pair `(min, max)`; got $(typeof(w)). " *
    "For expected bins that are not an interval, index the counts: " *
    "flatness(Histogram(x).weights[m])"))

"""
    flatness(counts::AbstractArray; criterion=:max_over_mean)
    flatness(histogram::BinnedObject[, window]; criterion=:max_over_mean)

Flatness ratio of the counts, `>= 1`, with `1` perfectly flat. `Inf` when nothing was sampled.
A `window` -- a range `min:max` or a `(min, max)` pair -- measures part of the coordinate only.

**An empty bin counts**: a bin the walker has not reached makes the histogram unflat, infinitely
so under `:mean_over_min`. A histogram covering three bins of thirty is not flat, it is
unfinished.

Only the model knows which bins are *expected*, so that choice is the caller's: give a coordinate
domain, or index the counts directly when the expected bins are not an interval, as for a
spectrum with unreachable energies:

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
        throw(ArgumentError(
            "unsupported criterion=$(criterion), use :max_over_mean or :mean_over_min"))
    end
end