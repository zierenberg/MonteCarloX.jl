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
