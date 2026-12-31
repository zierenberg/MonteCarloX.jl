"""
    NFoldRates(logweight; balance=MetropolisBalance(), change=delta_observable)
    NFoldRates(; β, balance=MetropolisBalance(), change=delta_observable)

Rate rule of the n-fold way (Bortz–Kalos–Lebowitz): event `(i, s_new)` gets the rate
`transition_rate(balance, logweight(lw, ΔE))`, the discrete-time accept step's balance
function read as a continuous-time rate. Under a kinetic sampler this is rejection-free
{Metropolis|Glauber} dynamics. Linear ensembles only; `change(sys, observable, i, s_new)`
supplies the observable difference.
"""
struct NFoldRates{E,B<:BalanceFunction,C}
    logweight::E
    balance::B
    change::C

    function NFoldRates(lw; balance::BalanceFunction=MetropolisBalance(),
                        change=delta_observable)
        assert_linear(lw, "n-fold rates")
        e = _as_logweight(lw)
        return new{typeof(e),typeof(balance),typeof(change)}(e, balance, change)
    end
end
NFoldRates(; β::Real, kwargs...) = NFoldRates(BoltzmannEnsemble(β=β); kwargs...)

@inline (rates::NFoldRates)(sys, i, s_new) = transition_rate(rates.balance,
    logweight(rates.logweight,
              rates.change(sys, Val(observable(rates.logweight)), i, s_new)))

"""
    SiteEvents(sys, rates; n_sites, alternatives, affected, apply!)

Event generator over the local transitions of `sys`: events are `(i, s_new)` pairs with
`rates(sys, i, s_new)` from the rate rule — a plain callable `(sys, i, s_new) -> rate` for
intrinsic dynamics, or [`NFoldRates`](@ref) for rejection-free sampling. Feed it to the KMC
loop like any event source:

    src = SiteEvents(sys, NFoldRates(β=β))
    advance!(KineticSampler(rng), src, total_time; modify! = modify!, observe!)

Rates are maintained in a MonteCarloX `EventRateTree`, by default through the
`local_alternatives`, `partners`, `length` and `modify!` names a spin system already
implements; the keywords replace those with a model-owned API. Modifying `sys` outside the
loop requires reconstructing the generator (O(N)).
"""
struct SiteEvents{S,R,V,A,P,F} <: AbstractEventHandlerRate{Tuple{Int,V}}
    sys::S
    rates::R
    tree::EventRateTree
    n_alt::Int
    alternatives::A
    affected::P
    apply!::F
end

function SiteEvents(sys, rates; n_sites::Integer = length(sys),
                    alternatives = local_alternatives, affected = partners, apply! = modify!)
    sts = alternatives(sys, 1)
    n_alt = length(sts)
    src = SiteEvents{typeof(sys),typeof(rates),eltype(sts),
                     typeof(alternatives),typeof(affected),typeof(apply!)}(
        sys, rates, EventRateTree(n_sites * n_alt), n_alt, alternatives, affected, apply!)
    for i in 1:n_sites
        _refresh_site!(src, i)
    end
    return src
end

function _refresh_site!(src::SiteEvents, i::Int)
    base = (i - 1) * src.n_alt
    sts = src.alternatives(src.sys, i)
    for a in 1:src.n_alt
        src.tree[base + a] = src.rates(src.sys, i, sts[a])
    end
    return nothing
end

Base.length(src::SiteEvents) = length(src.tree)
total_rate(src::SiteEvents) = total_rate(src.tree)

function next_event(rng::AbstractRNG, src::SiteEvents)
    event = next_event(rng, src.tree)
    i, a = fldmod1(event, src.n_alt)
    return (i, src.alternatives(src.sys, i)[a])
end

function modify!(src::SiteEvents, (i, s_new)::Tuple, t)
    src.apply!(src.sys, i, s_new)
    _refresh_site!(src, i)
    for j in src.affected(src.sys, i)      # duplicates re-derive the same rates: harmless
        _refresh_site!(src, j)
    end
    return nothing
end
