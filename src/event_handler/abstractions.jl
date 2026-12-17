# ── Event handlers ────────────────────────────────────────────────────────────
#
# Containers feeding the kinetic Monte Carlo loop. Two families:
#
#   AbstractEventHandlerRate{T} — events with RATES; the KMC step draws a Poissonian waiting
#       time from `total_rate` and an event of type T from `next_event`. Shipped:
#         EventRateTree           O(log N) Fenwick tree; update a few rates per event and
#                                 sample in one descent (the n-fold way's container)
#       A plain Vector{Float64} is the honest baseline and needs no handler at all.
#   AbstractEventHandlerTime{T} — events with SCHEDULED TIMES (EventQueue); the KMC step pops
#       the earliest event and advances the clock to it.
#
# Contract for a new rate handler: subtype AbstractEventHandlerRate{T} and provide
#   total_rate(h), next_event(rng, h), length(h)
# That is the whole of it -- a handler samples itself, so the core carries no scan over a
# handler's internals.

"""
    AbstractEventHandler{T}

Container of events of type `T` feeding the kinetic Monte Carlo loop. The two families differ in
what they hold, and so in how [`step!`](@ref) advances the clock:
[`AbstractEventHandlerRate`](@ref) holds **rates**, from which a waiting time is drawn, and
[`AbstractEventHandlerTime`](@ref) holds **scheduled times**, to which the clock jumps.

A handler holds numbers, never a system: it is the kinetic path's target, the twin of a
log-weight, and the model that writes into it stays the caller's own.
"""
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

A plain `Vector{Float64}` is the baseline and needs no handler at all — both generics accept
one, and `O(N)` per step is the honest cost of rates the model rebuilds anyway. A handler earns
its place by maintaining them better: [`EventRateTree`](@ref) is the shipped one, a Fenwick tree
whose update and draw are both `O(log N)`, which is what lets the n-fold way scale.

A new handler provides `total_rate`, `next_event` and `length`, and nothing else — it samples
itself, so no generic reaches into its internals.
"""
abstract type AbstractEventHandlerRate{T} <: AbstractEventHandler{T} end

#### Sampling a source ####

"""
    total_rate(source) -> Float64

Total event rate ΣR of an event source: a plain rate vector sums itself, and each
`AbstractEventHandlerRate` answers from whatever it maintains (`EventRateTree` reads its Fenwick
root in O(1)). Half the contract a new rate handler implements; `next_event` is the other half.
"""
total_rate(rates::AbstractVector) = sum(rates)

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
