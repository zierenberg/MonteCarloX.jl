# ── SiteEvents: the local-transition event generator ─────────────────────────
#
# An event source that maintains its own rate ledger from a model callback, covering every
# "sites change their local states" dynamics — the n-fold way on spin systems, contact
# processes, ecological lattice models:
#
#     events         (site i, target state s) for s in local_alternatives(sys, i)
#     rates          rates(sys, i, s) — the pluggable RATE RULE (see below)
#     locality       applying an event invalidates only site i and partners(sys, i)
#
# It lives HERE rather than in MonteCarloX because it holds a system: the core's event sources
# hold numbers only, and refreshing the rates a move invalidated is model knowledge — which
# sites are neighbours, what local states exist. MonteCarloX supplies the two pieces that are
# not: `EventRateTree` (O(log N) update and sampling) and `transition_rate`, the continuous-time
# reading of a balance function.
#
# The generator plugs into the ordinary KMC loop as any other event source: `step!` draws
# `(t, (i, s_new))`, and its event-application method refreshes the invalidated rates after
# calling the model-owned `apply!` callback.
#
# The rate rule is any callable `(sys, i, s_new) -> rate`:
#   • intrinsic dynamics — write the physics directly (infection/recovery rates, …);
#   • sampling — [`NFoldRates`](@ref)`(ensemble; balance)`: the Bortz–Kalos–Lebowitz n-fold
#     way, i.e. rejection-free {Metropolis|Glauber} dynamics. The n-fold way IS a Gillespie
#     algorithm: the kinetic sampler's clock over balance-induced local-transition rates.
#
# Spin systems use the site adapter names they already implement. Any other model can pass
# n_sites, alternatives, affected, apply!, and (for NFoldRates) change callables instead.

"""
    NFoldRates(logweight; balance=MetropolisBalance(), change)
    NFoldRates(; β, balance=MetropolisBalance(), change)

Rate rule of the n-fold way (Bortz–Kalos–Lebowitz): the event `(i, s_new)` gets the rate

    transition_rate(balance, logweight(lw, ΔE))

— the same balance function the Metropolis/Glauber accept step applies in discrete time,
read as a continuous-time rate. Sampling with `SiteEvents(sys, NFoldRates(BoltzmannEnsemble(β=β)))` under
a kinetic sampler is therefore rejection-free {Metropolis|Glauber} dynamics: time averages equal
the ensemble averages of the embedded chain. Linear ensembles only.

`change(sys, observable, i, s_new)` supplies the observable difference. The default uses the
optional `delta_observable` adapter; a model may provide its own callable instead.
"""
struct NFoldRates{E,B<:BalanceFunction,C}
    logweight::E
    balance::B
    change::C
    function NFoldRates(
        lw;
        balance::BalanceFunction=MetropolisBalance(),
        change = (sys, obs, i, s_new) -> delta_observable(sys, obs, i, s_new),
    )
        assert_linear(lw, "n-fold rates")
        e = _as_logweight(lw)
        return new{typeof(e),typeof(balance),typeof(change)}(e, balance, change)
    end
end
NFoldRates(
    ;
    β::Real,
    balance::BalanceFunction=MetropolisBalance(),
    change = (sys, obs, i, s_new) -> delta_observable(sys, obs, i, s_new),
) = NFoldRates(BoltzmannEnsemble(β=β); balance, change)

@inline (rates::NFoldRates)(sys, i, s_new) = transition_rate(rates.balance,
    logweight(rates.logweight,
              rates.change(sys, Val(observable(rates.logweight)), i, s_new)))

"""
    SiteEvents(sys, rates; n_sites, alternatives, affected, apply!)

Event generator over the local transitions of `sys`: events are `(i, s_new)` pairs with
`rates(sys, i, s_new)` from the rate rule — a plain callable for intrinsic dynamics, or
[`NFoldRates`](@ref) for rejection-free sampling. Feed to the KMC loop like any event
source:

    src = SiteEvents(sys, NFoldRates(β=β))
    advance!(KineticSampler(rng), src, total_time; modify! = modify!, observe!)

The generator maintains its rates itself, in a MonteCarloX `EventRateTree`. By default it uses
the `local_alternatives`, `partners`, `nsites`, and `modify!` adapter names a spin system already
implements. Supply `alternatives`, `affected`, `n_sites`, and `apply!` to use a model-owned API
instead. If you modify `sys` outside the loop, reconstruct the generator (O(N)).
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

function SiteEvents(
    sys,
    rates;
    n_sites::Integer = nsites(sys),
    alternatives = local_alternatives,
    affected = partners,
    apply! = modify!,
)
    sts = alternatives(sys, 1)
    n_alt = length(sts)
    le = SiteEvents{typeof(sys),typeof(rates),eltype(sts),
                    typeof(alternatives),typeof(affected),typeof(apply!)}(
        sys, rates, EventRateTree(n_sites * n_alt), n_alt, alternatives, affected, apply!)
    for i in 1:n_sites
        _refresh_site!(le, i)
    end
    return le
end

function _refresh_site!(le::SiteEvents, i::Int)
    base = (i - 1) * le.n_alt
    sts = le.alternatives(le.sys, i)
    for a in 1:le.n_alt
        le.tree[base + a] = le.rates(le.sys, i, sts[a])
    end
    return nothing
end

Base.length(le::SiteEvents) = length(le.tree)
total_rate(le::SiteEvents) = total_rate(le.tree)

function next_event(rng::AbstractRNG, le::SiteEvents)
    event = next_event(rng, le.tree)
    i, a = fldmod1(event, le.n_alt)
    return (i, le.alternatives(le.sys, i)[a])
end

# Apply a drawn event to the system and refresh the rates it invalidated.
function modify!(le::SiteEvents, (i, s_new)::Tuple, t)
    le.apply!(le.sys, i, s_new)
    _refresh_site!(le, i)
    for j in le.affected(le.sys, i)      # duplicates re-derive the same rates: harmless
        _refresh_site!(le, j)
    end
    return nothing
end
