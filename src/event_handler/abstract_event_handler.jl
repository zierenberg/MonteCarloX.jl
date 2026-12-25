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
    AbstractEventHandlerRate{T}

Event source holding events with **rates**: the kinetic step draws a waiting time from
[`total_rate`](@ref) and an event of type `T` from [`next_event`](@ref).

A plain `Vector{Float64}` is the baseline and needs no handler at all — both generics accept one,
and `O(N)` per step is the honest cost of rates the model rebuilds anyway. A handler earns its
place by maintaining them better: [`EventRateTree`](@ref) is the shipped one, a Fenwick tree whose
update and draw are both `O(log N)`, which is what lets the n-fold way scale.

A new handler provides [`total_rate`](@ref), [`next_event`](@ref) and `length`, and nothing else:
it samples itself, so no generic reaches into its internals.
"""
abstract type AbstractEventHandlerRate{T} <: AbstractEventHandler{T} end

"""
    AbstractEventHandlerTime{T}

Event source holding events with **scheduled times**: the kinetic step pops the earliest event of
type `T` and advances the clock to it, rather than drawing a waiting time. [`EventQueue`](@ref) is
the shipped member, the shape renewal processes and self-exciting (Hawkes) dynamics need.
"""
abstract type AbstractEventHandlerTime{T} <: AbstractEventHandler{T} end

#### Sampling a source ####

"""
    total_rate(source) -> Float64

Total event rate ΣR of an event source: a rate vector sums itself, a single rate is its own
total, and each `AbstractEventHandlerRate` answers from whatever it maintains (`EventRateTree` from one
Fenwick prefix sum). One of the three methods a rate handler implements, beside
[`next_event`](@ref) and `length`.
"""
total_rate(rates::AbstractVector) = sum(rates)
@inline total_rate(rate::Number) = Float64(rate)

"""
    next_event(rng, rates::AbstractVector) -> Int

Draw one event index proportional to `rates`. One or two rates short-circuit, a single `rand`
deciding between two; longer vectors use a two-sided cumulative scan from the cheaper end. A
single rate is the one event, drawn without consuming a random number.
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
