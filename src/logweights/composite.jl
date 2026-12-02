"""
    CompositeLogWeight(lws)

Sum of log-weights, `ln w = Σ fₖ(Oₖ)`, built with `+`. Observables may repeat, so `terms` is
the accessor rather than indexing by name.

Evaluating one that spans several observables needs the named payload, which is not built yet.
"""
struct CompositeLogWeight{names,T<:Tuple} <: AbstractLogWeight
    terms::T
end

function CompositeLogWeight(lws::Tuple)
    names = map(obsname, lws)
    n_distinct = length(unique(names))
    if n_distinct > 1 && DEFAULT_OBSERVABLE in names
        throw(ArgumentError(
            "composing log-weights over $(n_distinct) observables, but one still uses the " *
            "default name :$(DEFAULT_OBSERVABLE); name each explicitly, e.g. " *
            "LinearLogWeight(:E_pair, -β) + BinnedLogWeight(:M2, bins)"))
    end
    return CompositeLogWeight{names,typeof(lws)}(lws)
end

@inline terms(lw::CompositeLogWeight) = lw.terms
@inline observables(::CompositeLogWeight{names}) where {names} = names
@inline islinear(lw::CompositeLogWeight) = all(islinear, terms(lw))
@inline records(lw::CompositeLogWeight) = any(records, terms(lw))

Base.:+(a::AbstractLogWeight, b::AbstractLogWeight) = CompositeLogWeight((terms(a)..., terms(b)...))

# Folded with an explicit tail recursion: a Tuple keeps every term's type, so the sum inlines
# to straight-line arithmetic with no dynamic dispatch.
@inline _sum_logweight(ts::Tuple, x) = logweight(first(ts), x) + _sum_logweight(Base.tail(ts), x)
@inline _sum_logweight(::Tuple{}, x) = false
@inline _sum_delta(ts::Tuple, a...) = delta_logweight(first(ts), a...) + _sum_delta(Base.tail(ts), a...)
@inline _sum_delta(::Tuple{}, a...) = false

_one_observable(lw) = length(unique(observables(lw))) == 1 ? nothing : throw(ArgumentError(
    "this log-weight spans $(observables(lw)); evaluating it needs the named payload"))

@inline function logweight(lw::CompositeLogWeight, x)
    _one_observable(lw)
    return _sum_logweight(terms(lw), x)
end
@inline function delta_logweight(lw::CompositeLogWeight, Δ)
    _one_observable(lw)
    return _sum_delta(terms(lw), Δ)
end
@inline function delta_logweight(lw::CompositeLogWeight, old, new)
    _one_observable(lw)
    return _sum_delta(terms(lw), old, new)
end

StatsBase.coef(lw::CompositeLogWeight) = (_one_observable(lw); sum(coef, terms(lw)))
function StatsBase.coef(lw::CompositeLogWeight, obs::Symbol)
    sel = filter(t -> obsname(t) === obs, terms(lw))
    isempty(sel) && throw(ArgumentError("no log-weight on :$obs; observables are $(observables(lw))"))
    all(islinear, sel) || throw(ArgumentError("coef(:$obs) needs every :$obs term to be linear"))
    return sum(coef, sel)
end
