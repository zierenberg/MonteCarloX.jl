"""
    move_coordinates(lw, sys, δs) -> NamedTuple

The argument `accept!` is given: one entry per observable the log-weight `lw` declares — the
delta where that term is linear, the `x_old => x_new` endpoints where it is not. Shared by
[`spin_flip!`](@ref) and [`spin_exchange!`](@ref), which both hold a `δs` keyed by interaction
name.
"""
@inline move_coordinates(lw, sys, δs) =
    NamedTuple{observables(lw)}(map(t -> _coordinate_entry(t, sys, δs), logweight_terms(lw)))

@inline function _coordinate_entry(t, sys, δs)
    obs = Val(observable(t))
    Δ = coordinate_delta(sys, δs, obs)
    islinear(t) && return Δ
    x = coordinate_value(sys, δs, obs)
    return x => x + Δ
end

"""
    coordinate_delta(sys, δs, ::Val{name})
    coordinate_value(sys, δs, ::Val{name})

Change and absolute value of the named observable under the move recorded by `δs`. `:E` is the
energy walk over all terms, `:x` is MonteCarloX's unnamed default, and any other name is one
interaction term's own cached observable.
"""
@inline coordinate_delta(sys, δs, ::Val{:E}) = energy(sys.interactions, δs)
@inline coordinate_value(sys, δs, ::Val{:E}) = energy(sys)

@inline coordinate_delta(sys, δs, ::Val{:x}) = coordinate_delta(sys, δs, Val(:E))
@inline coordinate_value(sys, δs, ::Val{:x}) = coordinate_value(sys, δs, Val(:E))

@inline function coordinate_delta(sys, δs, ::Val{name}) where {name}
    haskey(δs, name) || throw(ArgumentError(
        "this move has no rule for observable :$(name); it serves :E (the energy walk over " *
        "all terms) and the interaction terms $(keys(δs)). A move that CONSERVES an " *
        "observable says so with a zero delta, not by omitting it."))
    return δs[name]
end
@inline coordinate_value(sys, δs, ::Val{name}) where {name} = sys.interactions[name].cache[]
