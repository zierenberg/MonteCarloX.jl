#### The log-weight layer ####
#
# A log-weight maps one observable to an unnormalized log weight; a named ensemble is a
# combination of them (src/ensembles/presets.jl). Every log-weight is callable, so
# the object and its partial application are the same thing: lw(x) == logweight(lw, x).
#
# The observable name exists only to route the fields of a multi-observable move. With a single
# coordinate there is nothing to route, so the name defaults to :arg and is required only
# where a CompositeLogWeight spans more than one coordinate.

"""
    AbstractLogWeight

Base type of the target layer: an unnormalized score over one named observable,
`logweight(lw, x)`, with the target `π(x) ∝ exp(logweight(x))`. Unnormalized is the point --
that is what separates a log-weight from a `logpdf`, and it is why `-βE` and a log-posterior
are the same kind of object here.

Every log-weight is callable, so `lw(x) == logweight(lw, x)`. Adding them composes
(`CompositeLogWeight`), which is the only composition rule: `ln w = Σ f_k(O_k)`. Two traits
decide how a sampler may use one: [`islinear`](@ref), whether a bare difference determines the
acceptance, and [`isadaptive`](@ref), whether it learns from what it sees.

Concrete terms: [`LinearLogWeight`](@ref), [`BinnedLogWeight`](@ref), [`BoxLogWeight`](@ref),
[`FunctionLogWeight`](@ref), [`CompositeLogWeight`](@ref), [`AdaptiveLogWeight`](@ref). Physics
names such as [`BoltzmannEnsemble`](@ref) are constructors over these, never separate types.
"""
abstract type AbstractLogWeight end

const DEFAULT_OBSERVABLE = :arg

@inline (lw::AbstractLogWeight)(x) = logweight(lw, x)

"""
    logweight(lw) -> lw

Every log-weight is callable, so the object and its partial application are the same thing.
""" 
@inline logweight(lw::AbstractLogWeight) = lw

"""
    obsname(lw) -> Symbol

The observable this log-weight acts on; `:arg` unless one was given.
"""
obsname(::AbstractLogWeight) = DEFAULT_OBSERVABLE

"""
    observables(lw) -> Tuple{Symbol}

The observables a move must supply deltas for, in declaration order.
"""
observables(lw::AbstractLogWeight) = (obsname(lw),)

"""
    islinear(lw) -> Bool

Whether `logweight(lw, Δ) == logweight(lw, x + Δ) - logweight(lw, x)`, so that a bare delta
determines the acceptance. Structural, never a flag.
"""
islinear(::AbstractLogWeight) = false

# A fixed log-weight has nothing to learn. Say so, instead of a MethodError:
# both verbs exist on the whole layer, and only an adaptive weight answers them.
_not_adaptive(lw, verb::AbstractString) = throw(ArgumentError(
    "$(nameof(typeof(lw))) is not adaptive -- isadaptive(lw) is false -- so $verb has nothing to " *
    "act on. Flat-histogram targets come from MulticanonicalEnsemble, WangLandauEnsemble or " *
    "SAMCEnsemble."))

"""
    adapt!(lw; kwargs...)

Advance the adaptation schedule of an adaptive log-weight. Multicanonical reshapes its values;
Wang-Landau advances its gain. SAMC adapts per visit and has no iteration-boundary operation.
"""
adapt!(lw::AbstractLogWeight; kwargs...) = _not_adaptive(lw, "adapt!")

"""
    isadaptive(lw) -> Bool

Whether the log-weight accumulates visit statistics (multicanonical, Wang-Landau).
"""
isadaptive(::AbstractLogWeight) = false

"""
    logweight(lw, x) -> Real

The log weight at `x`. Unnormalized: that is what separates it from a `logpdf`.
"""
function logweight end

"""
    logweight_terms(lw) -> Tuple

The log-weights a [`CompositeLogWeight`](@ref) sums; a one-tuple for anything else.
"""
logweight_terms(lw::AbstractLogWeight) = (lw,)

@inline _as_logweight(lw::AbstractLogWeight) = lw

function Base.:(==)(a::T, b::T) where {T<:AbstractLogWeight}
    all(getfield(a, f) == getfield(b, f) for f in fieldnames(T))
end

"""
    MonteCarloX.assert_linear(lw, what)

Construction-time gate for the samplers that factorize weights from differences alone — the
heat-bath conditional, local event rates, cluster bond probabilities. Not exported; `accept!`
states its own requirement inline.
"""
assert_linear(lw, what) =
    islinear(lw) ? nothing : throw(ArgumentError(
        "$what needs a linear log-weight (e.g. BoltzmannEnsemble(β = 0.4)); got $(typeof(lw))"))

#### Adaptive log-weights ####
#
# Declared here, implemented by the log-weights that learn their table (multicanonical,
# Wang-Landau). `isadaptive` above is the trait that says whether `record!` has anything to do.

"""
    record!(lw, x)

Record a visit at `x`. A no-op unless [`isadaptive`](@ref) holds.
"""
@inline record!(_lw, _x) = nothing

"""
    MonteCarloX.histogram(lw)

Visit histogram of an adaptive log-weight, as a [`BinnedObject`](@ref). Cleared by `reset!`.
Not exported: `histogram` is also Plots' plotting function, and a name a user who plots cannot
then write unqualified. The exported route is [`StatsBase.Histogram`](@ref), which wraps these counts in
`StatsBase.Histogram` (shares the array, does not copy) and plots directly.
"""
function histogram end

"""
    sampled(lw) -> BitArray

Mask over bins, `true` where the bin was sampled at any point in the run. Cumulative, unlike
the counts, which [`reset!`](@ref) clears at an iteration boundary. Use it to mask an estimate
down to the bins that carry data:

```julia
dos = values(logweight(sampler))[sampled(logweight(sampler))]
```
"""
function sampled end

"""
    gain(lw)

Current decrement of the sampled bin's log-weight. For Wang-Landau this is `log(f)`,
the logarithm of its multiplicative modification factor; for SAMC it is the step size `γₜ`.
"""
function gain end

"""
    set_gain!(lw, value)

Set the Wang-Landau [`gain`](@ref). SAMC updates its gain automatically.
"""
function set_gain! end
