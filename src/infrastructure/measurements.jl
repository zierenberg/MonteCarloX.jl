"""
    Measurement(observable, data)
    Measurement(observable => data)

One observable and the container its values go into: `observable(sys)` is pushed into `data`,
which may be a `Vector`, a `StatsBase.Histogram`, or anything that supports `push!`.
"""
struct Measurement{F,T}
    observable::F
    data::T
end

"""
    Measurement(pair::Pair)

Create a Measurement from a Pair of observable function => data container.
"""
Measurement(pair::Pair) = Measurement(pair.first, pair.second)

function measure!(measurement::Measurement, sys)
    value = measurement.observable(sys)
    push!(measurement.data, value)
end

"""
    reset!(measurement::Measurement)

Reset a single measurement to its initial state by clearing its data container.
For histogram-backed measurements this zeros the bin counts while preserving binning.
"""
function reset!(measurement::Measurement)
    if hasmethod(empty!, Tuple{typeof(measurement.data)})
        empty!(measurement.data)
        return measurement.data
    end
    throw(ArgumentError("unsupported measurement data container $(typeof(measurement.data)); define `empty!` support for this container"))
end

function Base.empty!(data::Histogram)
    fill!(data.weights, zero(eltype(data.weights)))
    return data
end

# Measurement schedules
"""
    MeasurementSchedule

When a [`Measurements`](@ref) records. Set by how it was constructed, never chosen directly:

- [`AlwaysSchedule`](@ref) -- every call; `measure!(obs, sys)`
- [`IntervalSchedule`](@ref) -- each time the time argument reaches the next multiple of
  `interval`; `measure!(obs, sys, t)`
- [`TimedSchedule`](@ref) -- at a fixed list of times, catching up on any it passed;
  `measure!(obs, sys, t)`
"""
abstract type MeasurementSchedule end

"""
    reset!(schedule::MeasurementSchedule)

Return a schedule's counters and checkpoints to their initial state, so the next
[`measure!`](@ref) records as if the run had just begun.
"""
function reset! end

"""
    AlwaysSchedule <: MeasurementSchedule

Record on every call. [`measure!`](@ref) takes no time argument.
"""
struct AlwaysSchedule <: MeasurementSchedule end

reset!(schedule::AlwaysSchedule) = schedule

"""
    IntervalSchedule <: MeasurementSchedule

Record once the time argument reaches the next multiple of `interval`.
"""
mutable struct IntervalSchedule <: MeasurementSchedule
    interval::Float64
    _checkpoint::Float64
    IntervalSchedule(interval) = new(interval, 0.0)
end

function reset!(schedule::IntervalSchedule)
    schedule._checkpoint = 0.0
    return schedule
end

"""
    TimedSchedule <: MeasurementSchedule

Record at each of `times`, sorted on construction. One call records every time it has passed
since the last, so a coarse `t` loses none of them.
"""
mutable struct TimedSchedule <: MeasurementSchedule
    times::Vector{Float64}
    checkpoint_idx::Int
    TimedSchedule(times) = new(sort(times), 1)
end

function reset!(schedule::TimedSchedule)
    schedule.checkpoint_idx = 1
    return schedule
end

# Main measurements container

"""
    Measurements(observables::NamedTuple; interval, labeltype = Int)
    Measurements(observables::NamedTuple, times; labeltype = Int)

Several named observables sharing one schedule, both fixed at construction. With neither
`interval` nor `times` every call records; see [`MeasurementSchedule`](@ref) for what each form
means and which [`measure!`](@ref) it takes. `labeltype` sets what a label may be.

A field is a bare observable, which records to `Float64[]`, or `observable => target`. One field
needs the usual trailing comma.

```julia
obs = Measurements((E = energy, M = magnetization))     # every call
measure!(obs, sys)

obs = Measurements((E = energy,); interval = 100)       # every 100 ticks of a clock you supply
measure!(obs, sys, sweep)

Measurements((E = energy, h = energy => fit(Histogram, Float64[], bins)); interval = 1)
```
"""
mutable struct Measurements{NT<:NamedTuple,S<:MeasurementSchedule,L}
    measurements::NT
    schedule::S
    labels::Vector{L}
end

"""
    labels(m::Measurements) -> Vector

The labels recorded alongside the observables, one per recorded tick, or empty if none were
given. A label says which of several sources a tick came from, such as the schedule position a
replica held when it was measured; [`sort_samples`](@ref) sorts by it afterwards.

`labeltype` at construction (`Int` by default) sets the type: an integer sorts into a vector,
any other identifier into a dictionary.
"""
labels(m::Measurements) = m.labels

"""
    times(m::Measurements)

Return the measurement time points for a [`TimedSchedule`](@ref).
"""
times(m::Measurements{NT,TimedSchedule}) where NT = m.schedule.times

"""
    data(m::Measurements, key::Symbol)

Return the raw data container for a named measurement.
"""
data(m::Measurements, key::Symbol) = m.measurements[key].data

# A field is `observable` or `observable => target`; a bare observable records to `Float64[]`.
@inline _as_measurement(m::Measurement) = m
@inline _as_measurement(p::Pair) = Measurement(p.first, p.second)
@inline _as_measurement(observable) = Measurement(observable, Float64[])

function Measurements(observables::NamedTuple; interval::Union{Nothing,Real}=nothing,
                      labeltype::Type=Int)
    nt = map(_as_measurement, observables)
    schedule = interval === nothing ? AlwaysSchedule() : IntervalSchedule(interval)
    return Measurements{typeof(nt),typeof(schedule),labeltype}(nt, schedule, labeltype[])
end

function Measurements(observables::NamedTuple, times::AbstractVector{<:Real};
                      labeltype::Type=Int)
    nt = map(_as_measurement, observables)
    schedule = TimedSchedule(Float64.(times))
    return Measurements{typeof(nt),typeof(schedule),labeltype}(nt, schedule, labeltype[])
end

# No `setindex!`: the measurements are a NamedTuple, fixed once built.
Base.getindex(m::Measurements, key::Symbol) = m.measurements[key]

# Tail recursion so the heterogeneous tuple unrolls and each `measure!` resolves statically.
@inline _measure_all!(::Tuple{}, _sys) = nothing
@inline function _measure_all!(ms::Tuple, sys)
    measure!(first(ms), sys)
    return _measure_all!(Base.tail(ms), sys)
end

@inline _reset_all!(::Tuple{}) = nothing
@inline function _reset_all!(ms::Tuple)
    reset!(first(ms))
    return _reset_all!(Base.tail(ms))
end

"""
    measure!(m::Measurements, sys[, t]; label = nothing)
    measure!(measurement::Measurement, sys)

Record one tick. [`AlwaysSchedule`](@ref) records on every call and rejects a `t`;
[`IntervalSchedule`](@ref) and [`TimedSchedule`](@ref) read `t` and may record nothing, once, or
several times. `label` is stored alongside the observables when given, saying which source the
sample came from -- see [`labels`](@ref) and [`sort_samples`](@ref).

On a single [`Measurement`](@ref): evaluate the observable and store the result.
"""
function measure!(m::Measurements{NT,AlwaysSchedule}, sys; label=nothing) where NT
    _measure_all!(values(m.measurements), sys)
    label === nothing || push!(m.labels, label)
    return nothing
end

measure!(::Measurements{NT,AlwaysSchedule}, sys, t; label=nothing) where NT = throw(ArgumentError(
    "this Measurements has no schedule, so a time means nothing to it: call measure!(m, sys), " *
    "or build it with an `interval` or a list of `times`"))

function measure!(m::Measurements{NT,IntervalSchedule}, sys, t; label=nothing) where NT
    schedule = m.schedule
    if t >= schedule._checkpoint
        _measure_all!(values(m.measurements), sys)
        label === nothing || push!(m.labels, label)
        schedule._checkpoint += schedule.interval
    end
end

function measure!(m::Measurements{NT,TimedSchedule}, sys, t; label=nothing) where NT
    schedule = m.schedule
    # Process all checkpoints that have been passed
    while schedule.checkpoint_idx <= length(schedule.times) &&
        t >= schedule.times[schedule.checkpoint_idx]

        _measure_all!(values(m.measurements), sys)
        label === nothing || push!(m.labels, label)
        schedule.checkpoint_idx += 1
    end
end

"""
    reset!(measurements::Measurements)

Reset all measurement data containers, the recorded labels, and the schedule state in-place.
"""
function reset!(m::Measurements)
    _reset_all!(values(m.measurements))
    empty!(m.labels)
    reset!(m.schedule)
    return m
end

"""
    is_complete(m::Measurements)

Check if all scheduled measurements are complete. Always `false` for schedules that are open-ended.
"""
is_complete(m::Measurements{NT,AlwaysSchedule}) where NT = false
is_complete(m::Measurements{NT,IntervalSchedule}) where NT = false
is_complete(m::Measurements{NT,TimedSchedule}) where NT =
    m.schedule.checkpoint_idx > length(m.schedule.times)
