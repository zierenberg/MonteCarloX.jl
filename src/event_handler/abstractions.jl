# ── Event handlers ────────────────────────────────────────────────────────────
#
# Containers feeding the kinetic Monte Carlo loop. Two families:
#
#   AbstractEventHandlerRate{T} — events with RATES; the KMC step draws a Poissonian waiting
#       time from `total_rate` and an event of type T from `next_event`. Members:
#         ListEventRateSimple     O(N) linear scan; the honest baseline for small/static N
#         ListEventRateActiveMask O(N) scan over ACTIVE events only; for models where events
#                                 switch on/off (e.g. contact processes)
#         EventRateTree           O(log N) Fenwick tree; the scaling path when events change
#                                 a few rates per step (n-fold way)
#   AbstractEventHandlerTime{T} — events with SCHEDULED TIMES (EventQueue); the KMC step pops
#       the earliest event and advances the clock to it.
#
# Contract for a new rate handler: subtype AbstractEventHandlerRate{T} and provide either
#   total_rate(h), next_event(rng, h), length(h), h.noevent      (own sampling — cf. the tree)
# or the index protocol the generic scan in kinetic.jl walks:
#   first_index(h), last_index(h), next_index(h, i), previous_index(h, i),
#   h.list_rate, length(h), h.noevent                            (cf. ListEventRateActiveMask)

abstract type AbstractEventHandler{T} end

"""
    AbstractEventHandlerTime{T}

Event source holding events with **scheduled times**: the kinetic step pops the earliest event
of type `T` and advances the clock to it, rather than drawing a waiting time. [`EventQueue`](@ref)
is the shipped member -- the shape renewal processes and self-exciting (Hawkes) dynamics need.
"""
abstract type AbstractEventHandlerTime{T} <: AbstractEventHandler{T} end

"""
    AbstractEventHandlerRate{T}

Event source holding events with **rates**: the kinetic step draws a waiting time from
[`total_rate`](@ref) and an event of type `T` from [`next_event`](@ref).
[`ListEventRateSimple`](@ref) is the `O(N)` baseline, [`ListEventRateActiveMask`](@ref) scans
only active events, [`EventRateTree`](@ref) is the `O(log N)` Fenwick tree for dynamics that
touch a few rates per step.

A new handler either does its own sampling (`total_rate`, `next_event`, `length`, `noevent`) or
exposes the index protocol the generic scan walks (`first_index`, `last_index`, `next_index`,
`previous_index`, `list_rate`, `length`, `noevent`).
"""
abstract type AbstractEventHandlerRate{T} <: AbstractEventHandler{T} end

function Base.getindex(event_handler::AbstractEventHandlerRate, index::Int64)
    return event_handler.list_rate[index]
end

#### Sampling a source ####

"""
    total_rate(source) -> Float64

Total event rate ΣR of an event source: a plain rate vector or an `AbstractEventHandlerRate`
(list handlers sum their rate list; `EventRateTree` reads its Fenwick root).
"""
total_rate(rates::AbstractVector) = sum(rates)
total_rate(event_handler::AbstractEventHandlerRate) = sum(event_handler.list_rate)

"""
    next_event(rng, rates::AbstractVector) -> Int

Draw one event index proportional to `rates`. One or two rates short-circuit (a single
`rand` decides two rates — the fast path for two-state problems); longer vectors use a
two-sided cumulative scan starting from the cheaper end.
"""
function next_event(rng::AbstractRNG, rates::AbstractVector)::Int
    n = length(rates)
    n == 1 && return 1
    if n == 2
        @inbounds return rand(rng) * (rates[1] + rates[2]) < rates[1] ? 1 : 2
    end
    sum_rates = sum(rates)
    theta = rand(rng) * sum_rates

    if theta < 0.5 * sum_rates
        index = 1
        cumulated_rates = rates[index]
        while cumulated_rates < theta && index < n
            index += 1
            @inbounds cumulated_rates += rates[index]
        end
        return index
    else
        index = n
        cumulated_rates_lower = sum_rates - rates[index]
        while cumulated_rates_lower > theta && index > 1
            index -= 1
            @inbounds cumulated_rates_lower -= rates[index]
        end
        return index
    end
end
@inline next_event(rng::AbstractRNG, rate::Number) = 1

# Same two-sided scan over a rate handler whose live events need index indirection
# (ListEventRateActiveMask); ListEventRateSimple below maps back to its event labels.
function next_event(rng::AbstractRNG, event_handler::AbstractEventHandlerRate{T})::T where T
    ne = length(event_handler)
    ne == 0 && return event_handler.noevent
    ne == 1 && return first_index(event_handler)
    sum_rates = total_rate(event_handler)
    theta::Float64 = rand(rng) * sum_rates
    index_last = last_index(event_handler)
    index_first = first_index(event_handler)

    if theta < 0.5 * sum_rates
        index = index_first
        cumulated_rates = event_handler.list_rate[index]
        while cumulated_rates < theta && index < index_last
            index = next_index(event_handler, index)
            @inbounds cumulated_rates += event_handler.list_rate[index]
        end
    else
        index = index_last
        cumulated_rates_lower = sum_rates - event_handler.list_rate[index]
        while cumulated_rates_lower > theta && index > index_first
            index = previous_index(event_handler, index)
            @inbounds cumulated_rates_lower -= event_handler.list_rate[index]
        end
    end
    return index
end
