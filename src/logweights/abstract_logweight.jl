"""
    AbstractLogWeight

The unnormalized log-weight of a sampling target, `π(x) ∝ exp(lw(x))`. Carrying no normalization
is what makes the layer broad: one type covers a normalized `logpdf`, an ensemble weight such as
`-βE`, and a log-posterior alike.

Every log-weight is callable, so `lw(x) == logweight(lw, x)`. Adding them composes
(`CompositeLogWeight`), which is the only composition rule: `ln w = Σ fₖ(Oₖ)`. Two traits
decide how a sampler may use one: [`islinear`](@ref), whether a bare difference determines the
acceptance, and [`isadaptive`](@ref), whether it learns from what it sees.

Concrete terms: [`LinearLogWeight`](@ref), [`BinnedLogWeight`](@ref), [`BoxLogWeight`](@ref),
[`FunctionLogWeight`](@ref), [`CompositeLogWeight`](@ref), [`AdaptiveLogWeight`](@ref). Physics
names such as [`BoltzmannEnsemble`](@ref) are constructors over these, never separate types.
"""
abstract type AbstractLogWeight end

#### Evaluating a log-weight ####

"""
    logweight(lw, x) -> Real

The log weight at `x`. Unnormalized: that is what separates it from a `logpdf`.
"""
function logweight end
@inline (lw::AbstractLogWeight)(x) = logweight(lw, x)
@inline logweight(lw::AbstractLogWeight) = lw            # itself, for composition and dispatch
@inline _as_logweight(lw::AbstractLogWeight) = lw        # a callable wraps, a log-weight passes

function Base.:(==)(a::T, b::T) where {T<:AbstractLogWeight}
    all(getfield(a, f) == getfield(b, f) for f in fieldnames(T))
end

"""
    logweight_terms(lw) -> Tuple

The log-weights a [`CompositeLogWeight`](@ref) sums; a one-tuple for anything else.
"""
logweight_terms(lw::AbstractLogWeight) = (lw,)

# How one term finds its own coordinate in `x` (compiles away)
@inline _coordinate(lw::AbstractLogWeight, x::NamedTuple) = getproperty(x, observable(lw))
@inline _coordinate(::AbstractLogWeight, x) = x

#### The observables a log-weight is defined over ####

const DEFAULT_OBSERVABLE = :x

"""
    observable(lw) -> Symbol

The single observable one term acts on; `:x` unless one was given. A target built from several
terms answers [`observables`](@ref) instead.
"""
observable(::AbstractLogWeight) = DEFAULT_OBSERVABLE

"""
    observables(lw) -> Tuple{Symbol}

The observables a move must supply deltas for, in declaration order: the field names of the
named tuple `accept!` takes. Always `map(observable, logweight_terms(lw))`, which a
[`CompositeLogWeight`](@ref) keeps in its type so the lookup folds away.
"""
observables(lw::AbstractLogWeight) = (observable(lw),)

#### Traits and the gate they guard ####

"""
    islinear(lw) -> Bool

Whether `logweight(lw, Δ) == logweight(lw, x + Δ) - logweight(lw, x)`, so that a bare delta
determines the acceptance. Structural, never a flag.
"""
islinear(::AbstractLogWeight) = false

# Construction-time gate for the samplers that factorize weights from differences alone
assert_linear(lw, what) =
    islinear(lw) ? nothing : throw(ArgumentError(
        "$what needs a linear log-weight; got $(typeof(lw))"))

"""
    isadaptive(lw) -> Bool

Whether the log-weight accumulates visit statistics (multicanonical, Wang-Landau).
[`record!`](@ref) and [`adapt!`](@ref) answer for every log-weight, a fixed one recording nothing
and refusing to adapt; `MonteCarloX.histogram`, [`sampled`](@ref), [`gain`](@ref) and
[`set_gain!`](@ref) exist only where this holds.
"""
isadaptive(::AbstractLogWeight) = false

#### The adaptive interface ####

"""
    record!(lw, x)

Record a visit at `x`. A no-op unless [`isadaptive`](@ref) holds.
"""
@inline record!(::AbstractLogWeight, _x) = nothing

"""
    adapt!(lw; kwargs...)

Advance the adaptation schedule of an adaptive log-weight. Multicanonical reshapes its values;
Wang-Landau advances its gain. SAMC adapts per visit and has no iteration-boundary operation.

A fixed log-weight has nothing to learn, and says so instead of raising a MethodError.
"""
adapt!(lw::AbstractLogWeight; kwargs...) = throw(ArgumentError(
    """$(nameof(typeof(lw))) is not adaptive so adapt! has nothing to act on.
    Flat-histogram targets come from MulticanonicalEnsemble, WangLandauEnsemble or SAMCEnsemble.
    """))

"""
    MonteCarloX.histogram(lw)

Visit histogram of an adaptive log-weight, as a [`BinnedObject`](@ref). Cleared by `reset!`.
Not exported: `histogram` is also Plots' plotting function, and a name a user who plots cannot
then write unqualified. The exported route is [`StatsBase.Histogram`](@ref), which wraps these
counts (sharing the array, not copying) and plots directly.
"""
function histogram end

"""
    sampled(lw) -> Array{Bool}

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

Set the gain of a protocol that has a settable one, which is Wang-Landau alone: SAMC's follows
its own schedule, and Multicanonical has none. Either raises an error naming the reason.
"""
function set_gain! end