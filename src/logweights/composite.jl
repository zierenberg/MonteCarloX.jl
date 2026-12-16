"""
    CompositeLogWeight(lws)

Sum of log-weights, `ln w = Σ fₖ(Oₖ)`, built with `+`. Observables may repeat, so
`logweight_terms` is the accessor rather than indexing by name.

Evaluating one that spans several observables takes a named tuple with one field per observable,
`lw((E = …, M = …))`; a bare `x` is refused unless every term reads the same observable. The move
supplies that tuple -- in MCXSpins the update builds it from the interactions.
"""
struct CompositeLogWeight{names,T<:Tuple} <: AbstractLogWeight
    terms::T
end

CompositeLogWeight(lws::Tuple) = CompositeLogWeight{map(observable, lws),typeof(lws)}(lws)

@inline logweight_terms(lw::CompositeLogWeight) = lw.terms
@inline observables(::CompositeLogWeight{names}) where {names} = names
@inline islinear(lw::CompositeLogWeight) = all(islinear, logweight_terms(lw))
@inline isadaptive(lw::CompositeLogWeight) = any(isadaptive, logweight_terms(lw))

Base.:+(a::AbstractLogWeight, b::AbstractLogWeight) =
    CompositeLogWeight((logweight_terms(a)..., logweight_terms(b)...))

# `logweight` is linear in the sum of its terms
@inline _sum_logweight(terms::Tuple, x) =
    logweight(first(terms), _coordinate(first(terms), x)) + _sum_logweight(Base.tail(terms), x)
@inline _sum_logweight(::Tuple{}, _x) = false 

@inline _assert_one_observable(lw) = allequal(observables(lw)) ? nothing : throw(ArgumentError(
    "this log-weight spans $(observables(lw)); evaluating it needs the named deltas"))

# evaulate the composite log-weight on either a bare x or on a tuple of named observables. 
@inline logweight(lw::CompositeLogWeight, x) =
    (_assert_one_observable(lw); _sum_logweight(logweight_terms(lw), x))
@inline logweight(lw::CompositeLogWeight, x::NamedTuple) =
    _sum_logweight(logweight_terms(lw), x)

# coef is the sum of the slopes of linear terms per named observable or the sum of all terms if no observable is specified.
function StatsBase.coef(lw::CompositeLogWeight, obs::Symbol)
    sel = filter(t -> observable(t) === obs, logweight_terms(lw))
    isempty(sel) && throw(ArgumentError("no log-weight on :$obs; observables are $(observables(lw))"))
    all(islinear, sel) || throw(ArgumentError("coef(:$obs) needs every :$obs term to be linear"))
    return sum(coef, sel)
end
StatsBase.coef(lw::CompositeLogWeight) =
    (_assert_one_observable(lw); coef(lw, observable(first(logweight_terms(lw)))))
