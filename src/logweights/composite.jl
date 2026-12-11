"""
    CompositeLogWeight(lws)

Sum of log-weights, `ln w = Σ fₖ(Oₖ)`, built with `+`. Observables may repeat, so `logweight_terms` is
the accessor rather than indexing by name.

Evaluating one that spans several observables needs the named deltas, which are not built yet.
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

@inline logweight_terms(lw::CompositeLogWeight) = lw.terms
@inline observables(::CompositeLogWeight{names}) where {names} = names
@inline islinear(lw::CompositeLogWeight) = all(islinear, logweight_terms(lw))
@inline isadaptive(lw::CompositeLogWeight) = any(isadaptive, logweight_terms(lw))

Base.:+(a::AbstractLogWeight, b::AbstractLogWeight) =
    CompositeLogWeight((logweight_terms(a)..., logweight_terms(b)...))

# Folded with an explicit tail recursion: a Tuple keeps every term's type, so the sum inlines
# to straight-line arithmetic with no dynamic dispatch.
@inline _sum_logweight(ts::Tuple, x) = logweight(first(ts), x) + _sum_logweight(Base.tail(ts), x)
@inline _sum_logweight(::Tuple{}, x) = false

# `observables` is a type parameter, so `allequal` folds to a constant and the throw is dead
# code — unlike `length(unique(...))`, which allocated a Vector on every call.
@inline _one_observable(lw) = allequal(observables(lw)) ? nothing : throw(ArgumentError(
    "this log-weight spans $(observables(lw)); evaluating it needs the named deltas"))

@inline function logweight(lw::CompositeLogWeight, x)
    _one_observable(lw)
    return _sum_logweight(logweight_terms(lw), x)
end

@inline function logweight(lw::CompositeLogWeight, x::NamedTuple)
    sum(logweight(term, getproperty(x, obsname(term))) for term in logweight_terms(lw))
end

StatsBase.coef(lw::CompositeLogWeight) = (_one_observable(lw); sum(coef, logweight_terms(lw)))
function StatsBase.coef(lw::CompositeLogWeight, obs::Symbol)
    sel = filter(t -> obsname(t) === obs, logweight_terms(lw))
    isempty(sel) && throw(ArgumentError("no log-weight on :$obs; observables are $(observables(lw))"))
    all(islinear, sel) || throw(ArgumentError("coef(:$obs) needs every :$obs term to be linear"))
    return sum(coef, sel)
end
