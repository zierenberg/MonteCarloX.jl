# Add δ to position i and all its Fenwick ancestors.
@inline function fenwick_add!(tree::Vector{Float64}, i::Int, δ::Float64)
    n = length(tree)
    while i <= n
        @inbounds tree[i] += δ
        i += i & (-i)
    end
    return nothing
end

# Prefix sum rates[1] + … + rates[i].
@inline function fenwick_prefix(tree::Vector{Float64}, i::Int)
    acc = 0.0
    while i > 0
        @inbounds acc += tree[i]
        i -= i & (-i)
    end
    return acc
end

# First index whose prefix sum reaches x ∈ (0, total]; a single top-down descent.
function fenwick_sample(tree::Vector{Float64}, x::Float64)
    i = 0
    mask = prevpow(2, length(tree))
    while mask > 0
        k = i + mask
        if k <= length(tree) && (@inbounds tree[k]) < x
            x -= @inbounds tree[k]
            i = k
        end
        mask >>= 1
    end
    return i + 1
end

"""
    EventRateTree(n) <: AbstractEventHandlerRate{Int}

Fenwick-tree event handler over `n` events. Rates are read and written by index (`handler[i]`,
`handler[i] = r`) in `O(log n)`, and [`next_event`](@ref) draws one proportional to the current
rates in a single descent. That is what lets the n-fold way scale: an event changes only a few
rates, and neither the update nor the draw rescans the rest.

Float drift accumulates additively over very long runs, so rebuild the handler if exact totals
matter.
"""
mutable struct EventRateTree <: AbstractEventHandlerRate{Int}
    rates::Vector{Float64}
    tree::Vector{Float64}
end
EventRateTree(n::Int) = EventRateTree(zeros(n), zeros(n))

Base.length(handler::EventRateTree) = length(handler.rates)
Base.@propagate_inbounds function Base.getindex(handler::EventRateTree, i::Int)
    @boundscheck checkbounds(handler.rates, i)
    return @inbounds handler.rates[i]
end

Base.@propagate_inbounds function Base.setindex!(handler::EventRateTree, r::Float64, i::Int)
    @boundscheck checkbounds(handler.rates, i)
    fenwick_add!(handler.tree, i, r - (@inbounds handler.rates[i]))
    @inbounds handler.rates[i] = r
    return r
end

"""
    total_rate(handler::EventRateTree)

Total event rate ΣR as one Fenwick prefix sum: `count_ones(n)` reads, so a single read when `n`
is a power of two and `O(log n)` at worst.
"""
total_rate(handler::EventRateTree) = fenwick_prefix(handler.tree, length(handler.tree))

next_event(rng::AbstractRNG, handler::EventRateTree) =
    fenwick_sample(handler.tree, rand(rng) * total_rate(handler))
