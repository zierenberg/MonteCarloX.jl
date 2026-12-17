"""
    AbstractSelectSampler <: AbstractMarkovChainSampler

Sampler family whose primitive is **candidate selection**: sampling from a weighted distribution
over candidates. There is nothing to refuse, hence no `accepted` counter — which is why this is a
sibling of [`AbstractAcceptSampler`](@ref) rather than a refinement of it.

[`GibbsSampler`](@ref) draws from a conditional the system supplies, of which
[`heat_bath_logweights`](@ref) builds the heat-bath set.

The contract is `steps` and a [`select!`](@ref) method. The sampler carries no target: the
conditional is the system's, and so is the mapping from a drawn index back to a candidate.
"""
abstract type AbstractSelectSampler <: AbstractMarkovChainSampler end

"""
    GibbsSampler(rng, conditional)

Draw a coordinate or block from a conditional the system writes. `conditional(state, i)` returns
either the **log-weights** of its candidates, a tuple or vector, in which case [`select!`](@ref)
returns the index of the one drawn; or an object sampleable with `rand(rng, ·)`, in which case
it returns the value drawn. The sampler holds the closure only to call it: MonteCarloX never
inspects `state`, the candidates, or what an index means.
"""
mutable struct GibbsSampler{RNG<:AbstractRNG,C} <: AbstractSelectSampler
    rng::RNG
    conditional::C
    steps::Int
end
GibbsSampler(rng::AbstractRNG, conditional) = GibbsSampler(rng, conditional, 0)

"""
    select!(sampler::GibbsSampler, logweights) -> Int
    select!(sampler::GibbsSampler, distribution) -> value
    select!(sampler::GibbsSampler, state, i)

Draw one candidate and count the update. Given a tuple or vector of **log**-weights, the draw is
tower sampling over them and the result is the **index** of the candidate taken -- MonteCarloX
never sees the candidates themselves, so they may be of any type and need not be collected.
Given anything else, the draw is `rand(rng, distribution)` and the result is the value drawn.

The three-argument form asks the system for the conditional first,
`select!(sampler, sampler.conditional(state, i))`. Nothing is applied: the caller maps the index
to its own candidate and decides what a re-drawn current state means.
"""
function select!(sampler::GibbsSampler, conditional)
    selected = _conditional_draw(sampler.rng, conditional)
    sampler.steps += 1
    return selected
end

select!(sampler::GibbsSampler, state, i) = select!(sampler, sampler.conditional(state, i))

@inline _conditional_draw(rng, distribution) = rand(rng, distribution)
@inline _conditional_draw(rng, logweights::Tuple) = _weighted_index(rng, logweights)
@inline _conditional_draw(rng, logweights::AbstractVector{<:Real}) = _weighted_index(rng, logweights)

# At least one candidate must carry weight, which the largest log-weight reports.
@inline _assert_some_finite(largest::Real) = isfinite(largest) || throw(ArgumentError(
    "conditional logweight must be finite or -Inf, with at least one finite value"))

# Integer log-weights are compared by a widened difference: `typemax(UInt) - 1` and
# `typemax(UInt)` collapse onto the same Float64, so subtracting a maximum would lose them.
@inline _logweight_difference(a::Real, b::Real) = b - a
@inline _logweight_difference(a::Signed, b::Signed) = float(widen(b) - widen(a))
@inline _logweight_difference(a::Unsigned, b::Unsigned) =
    b >= a ? float(widen(b) - widen(a)) : -float(widen(a) - widen(b))

# Two candidates are the common local update, and need no scan.
@inline function _weighted_index(rng, logweights::NTuple{2,LW}) where {LW<:Real}
    a, b = logweights
    _assert_some_finite(max(a, b))
    difference = _logweight_difference(a, b)
    r = rand(rng)
    w = exp(difference)
    isfinite(w) && return r * (1 + w) < 1 ? 1 : 2
    w = exp(-difference)                       # reverse the ratio when exp overflows
    return r * (1 + w) < w ? 1 : 2
end

# A tuple carries its length in the type, so each weight is exponentiated once and the scan
# unrolls -- the vector path below cannot reuse them without allocating a temporary.
@inline function _weighted_index(rng, logweights::NTuple{N,LW}) where {N,LW<:Real}
    largest = maximum(logweights)
    _assert_some_finite(largest)
    weights = map(lw -> exp(float(lw) - float(largest)), logweights)
    r = rand(rng) * sum(weights)
    cumulative = zero(r)
    @inbounds for k in 1:N
        cumulative += weights[k]
        r < cumulative && return k
    end
    return N
end

function _weighted_index(rng, logweights)
    isempty(logweights) && throw(ArgumentError("conditional must offer at least one candidate"))
    largest = maximum(logweights)
    _assert_some_finite(largest)
    total = zero(float(largest))
    @inbounds for lw in logweights
        total += exp(float(lw) - float(largest))
    end
    r = rand(rng) * total
    cumulative = zero(total)
    @inbounds for k in eachindex(logweights)
        cumulative += exp(float(logweights[k]) - float(largest))
        r < cumulative && return k
    end
    return @inbounds last(eachindex(logweights))
end

reset!(sampler::GibbsSampler) = _reset!(sampler)

"""
    heat_bath_logweights(logweight, changes) -> log-weights

Conditional log-weights of a set of candidates from a **linear** `logweight` and the observable
`changes` they would cause, `ln w_k = logweight(lw, Δ_k)`. Measured from whatever state the
changes are relative to, so that state's own entry is `Δ = 0`; a common offset cancels in the
conditional, which is why linearity is required.

Numbers in, numbers out: the system enumerates its candidates and supplies the changes, then
maps the index [`select!`](@ref) returns back to its own candidate.

```julia
conditional(sys, i) = heat_bath_logweights(lw, my_local_changes(sys, i))
k = select!(GibbsSampler(rng, conditional), sys, i)
```
"""
@inline function heat_bath_logweights(lw, changes)
    weight = _as_logweight(lw)
    islinear(weight) || throw(ArgumentError(
        "heat bath needs a linear log-weight, since the conditional is formed from " *
        "differences; got $(typeof(weight))"))
    return map(Δ -> logweight(weight, Δ), changes)
end
