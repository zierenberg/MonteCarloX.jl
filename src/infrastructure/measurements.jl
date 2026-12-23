# Measurement framework
# Based on examples/api.ipynb

"""
    Measurement{F,T}

A measurement consisting of an observable function and a data container.

# Fields
- `observable::F`: Function that extracts a value from the system
- `data::T`: Container for storing measurements (Vector, Histogram, etc.)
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

"""
    measure!(measurement::Measurement, sys)

Evaluate the observable on the system and store the result. The [`Measurements`](@ref) methods
decide when to call it.
"""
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

Abstract type for different measurement scheduling strategies.
"""
abstract type MeasurementSchedule end

"""
    AlwaysSchedule <: MeasurementSchedule

Record on every call. [`measure!`](@ref) takes no time argument.
"""
struct AlwaysSchedule <: MeasurementSchedule end

"""
    IntervalSchedule <: MeasurementSchedule

Schedule measurements at regular intervals.

# Fields
- `interval::Float64`: Time/step interval between measurements
- `_checkpoint::Float64`: Internal checkpoint for next measurement
"""
mutable struct IntervalSchedule <: MeasurementSchedule
    interval::Float64
    _checkpoint::Float64
    IntervalSchedule(interval) = new(interval, 0.0)
end

"""
    TimedSchedule <: MeasurementSchedule

Schedule measurements at a fixed list of times.

# Fields
- `times::Vector{Float64}`: Sorted vector of measurement times
- `checkpoint_idx::Int`: Current index in times vector
"""
mutable struct TimedSchedule <: MeasurementSchedule
    times::Vector{Float64}
    checkpoint_idx::Int
    TimedSchedule(times) = new(sort(times), 1)
end

"""
    reset!(schedule::MeasurementSchedule)

Reset schedule counters/checkpoints back to their initial state.
"""
reset!(schedule::AlwaysSchedule) = schedule

function reset!(schedule::IntervalSchedule)
    schedule._checkpoint = 0.0
    return schedule
end

function reset!(schedule::TimedSchedule)
    schedule.checkpoint_idx = 1
    return schedule
end

# Main measurements container

"""
    Measurements{NT<:NamedTuple,S<:MeasurementSchedule,L}

Several named measurements sharing one schedule. The set is fixed at construction.

# Fields
- `measurements::NT`: named `Measurement`s
- `schedule::S`: when to measure
- `labels::Vector{L}`: recorded labels, empty unless [`measure!`](@ref) is given one
"""
mutable struct Measurements{NT<:NamedTuple,S<:MeasurementSchedule,L}
    measurements::NT
    schedule::S
    labels::Vector{L}
end

"""
    labels(m::Measurements) -> Vector

The labels recorded alongside the observables, one per recorded tick, or empty if none were
given. A label says which of several sources a tick came from — the ladder position a replica
held when it was measured, say — and [`sort_samples`](@ref) sorts by it afterwards.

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

"""
    Measurements(observables::NamedTuple; labeltype=Int)
    Measurements(observables::NamedTuple; interval, labeltype=Int)
    Measurements(observables::NamedTuple, times; labeltype=Int)

Build from named observables. With no `interval` and no `times` every call records, which is
plain sequential recording and needs no clock:

```julia
obs = Measurements((E = energy, M = magnetization))
measure!(obs, sys)

obs = Measurements((E = energy,); interval = 100)   # every 100 ticks of a clock you supply
measure!(obs, sys, sweep)
```

A field is a bare observable, which records to `Float64[]`, or `observable => target`:

```julia
Measurements((E = energy,
              h = energy => fit(Histogram, Float64[], bins)); interval = 1)
```

One field needs the usual trailing comma: `(E = energy,)`.
"""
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
    measure!(measurements, sys, t; label=nothing)

Perform the measurements due at time `t` — at regular intervals for an `IntervalSchedule`, at
every passed checkpoint for a [`TimedSchedule`](@ref).

`label` records which source this sample came from, on the same tick as the observables, and is
stored only when given. See [`labels`](@ref).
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

Check if all scheduled measurements are complete. Always `false` for an interval schedule, which
is open-ended.
"""
is_complete(m::Measurements{NT,AlwaysSchedule}) where NT = false
is_complete(m::Measurements{NT,IntervalSchedule}) where NT = false
is_complete(m::Measurements{NT,TimedSchedule}) where NT =
    m.schedule.checkpoint_idx > length(m.schedule.times)
