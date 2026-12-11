# Event handlers

An event source supplies rates and identifies the event selected by
[`Gillespie`](@ref). A rate vector works for a small loop; the caller must update it
when the state changes. Event handlers can maintain rates and refresh them after a move.

## Choosing a handler

| Handler | Purpose |
|---|---|
| `ListEventRateSimple` | User-maintained event/rate list |
| `ListEventRateActiveMask` | User-maintained list with active/inactive events |
| `EventRateTree` | Indexed rates with efficient updates and selection |
| `EventQueue` | Events scheduled at explicit times, rather than sampled from rates |
| `ReactionEvents` | Reaction channels and state-dependent propensities |
| `SiteEvents` | Local site transitions and their state-dependent rates |

The lists and tree store rates; the caller must update them. `ReactionEvents`
and `SiteEvents` connect a model to a rate rule and refresh rates after their
own `modify!`. They are experimental.

## Reaction events

For a well-mixed conversion `A ⇌ B`, the two events are **reaction channels**,
not individual particles. Their propensities are `k₁ A` and `k₂ B`. After
either channel fires, `ReactionEvents` updates the system and recomputes both
propensities:

```@example handlers
using Random, MonteCarloX

mutable struct Conversion <: AbstractSystem
    a::Int
    b::Int
end
MonteCarloX.nreactions(::Conversion) = 2
function MonteCarloX.modify!(s::Conversion, reaction::Int, t)
    if reaction == 1
        s.a -= 1
        s.b += 1
    else
        s.a += 1
        s.b -= 1
    end
    return nothing
end
propensity(s, r) = r == 1 ? 0.2 * s.a : 0.1 * s.b

sys = Conversion(50, 0)
source = ReactionEvents(sys, propensity)
kmc = Gillespie(Xoshiro(42))
for _ in 1:100
    t, reaction = step!(kmc, source)
    isnothing(reaction) && break
    modify!(source, reaction, t)
end
(a = sys.a, b = sys.b, time = time(kmc))
```

## Site events

[`SiteEvents`](@ref) uses events `(site, new_state)` and a rate rule
`rates(sys, site, new_state)`. Its model supplies `nsites`, `local_alternatives`,
`partners`, and `modify!`. After a move it refreshes the changed site and its
partners, so `partners` must include every site whose rates can change.
See the [Ising example](@ref kmc-ising).

If a system is modified outside its handler, reconstruct the handler before
sampling again.

[`NFoldRates`](@ref) combines a linear log-weight and balance function with `SiteEvents`
to implement the n-fold way. The complete [contact-process](../generated/contact_process.md)
and [dimerization](../generated/gillespie_dimerization.md) examples use model-defined rates.

## API reference

```@docs
AbstractEventHandlerRate
AbstractEventHandlerTime
ListEventRateSimple
ListEventRateActiveMask
EventQueue
SiteEvents
NFoldRates
ReactionEvents
EventRateTree
nreactions
MonteCarloX.total_rate
event_source
observe!
add!
time
set_time!
```
