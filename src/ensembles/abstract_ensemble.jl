"""
    AbstractEnsemble

Base type for all ensemble objects. An ensemble assigns a log-weight to the coordinate its
sampling is parameterized by — an energy (`BoltzmannEnsemble`), a parameter vector (a Bayesian
`FunctionEnsemble`), a binned reaction coordinate (`MulticanonicalEnsemble`).
"""
abstract type AbstractEnsemble end

function Base.:(==)(a::T, b::T) where {T<:AbstractEnsemble}
    all(getfield(a, f) == getfield(b, f) for f in fieldnames(T))
end

@inline _as_ensemble(e::AbstractEnsemble) = e
@inline _as_ensemble(e) = FunctionEnsemble(e)

"""
    linear_logweight(ens::AbstractEnsemble) -> Bool

Whether `logweight(ens, Δarg) == logweight(ens, arg + Δarg) - logweight(ens, arg)`
holds, i.e. the logweight is linear in its argument so that Metropolis-family
algorithms can work with argument differences alone.

Defaults to `false`. Ensembles that satisfy linearity must opt in.
"""
linear_logweight(::AbstractEnsemble) = false

"""
    logweight(ens::AbstractEnsemble)

Return the ensemble's logweight as a read-only callable (for tabulated ensembles: the
underlying binned object). To modify weights, use [`set_logweight!`](@ref) and
[`update_logweight!`](@ref).
"""
function logweight(ens::AbstractEnsemble)
    throw(ArgumentError("logweight not implemented for ensemble type $(typeof(ens))"))
end

"""
    logweight(ens::AbstractEnsemble, arg)

Evaluate the ensemble's logweight on `arg` — the quantity the ensemble's weight is
parameterized by (energy for `BoltzmannEnsemble`, parameter vector for a Bayesian
`FunctionEnsemble`, reaction coordinate for a `MulticanonicalEnsemble`).
"""
function logweight(ens::AbstractEnsemble, arg)
    return logweight(ens)(arg)
end

"""
    set_logweight!(ens::AbstractEnsemble, args...)

Overwrite (part of) an ensemble's tabulated logweight. Provided by adaptive ensembles
(multicanonical); see their methods for the accepted arguments.
"""
function set_logweight! end

"""
    update_logweight!(ens::AbstractEnsemble; kwargs...)

Adapt an ensemble's logweight in place from its recorded statistics (multicanonical: refine
the weights from the histogram; Wang-Landau: shrink the modification factor).
"""
function update_logweight! end

"""
    assert_linear_ensemble(ensemble, what)

Throw unless [`linear_logweight`](@ref) holds. The gate for every method that factorizes
weights locally from argument DIFFERENCES alone — the heat-bath conditional (`resample!`),
local event rates (`NFoldRates`), cluster bond probabilities. Nonlinear ensembles
(multicanonical, Wang-Landau) couple every local weight to the global argument; use the
two-argument `accept!(alg, arg_new, arg_old)` path instead.
"""
assert_linear_ensemble(ensemble, what) =
    linear_logweight(ensemble) ? nothing : throw(ArgumentError(
        "$what requires a linear log-weight ensemble (e.g. BoltzmannEnsemble); got $(typeof(ensemble))"))

"""
    MonteCarloX.histogram(ens)

Visit histogram of a flat-histogram ensemble (multicanonical, Wang-Landau) as a
[`BinnedObject`](@ref); `get_values` reads the counts. Cleared by `reset!`.

**Not exported**: `histogram` is also Plots' plotting function, and several examples call that
one unqualified. Reach it as `MonteCarloX.histogram(ens)`.
"""
function histogram end

"""
    MonteCarloX.visited(ens)

Boolean mask over bins, `true` where the bin has been visited at any point in the run. Unlike
[`MonteCarloX.histogram`](@ref) it is cumulative: `reset!` clears the histogram, not this.
Used to restrict a density-of-states estimate to its support.

**Not exported** — reach it as `MonteCarloX.visited(ens)`.
"""
function visited end

"""
    modification_factor(ens)

Wang-Landau modification factor `ln f`: the amount by which the visited bin's log-weight is
decremented on every accepted step. [`update_logweight!`](@ref) shrinks it toward zero.
See also [`set_modification_factor!`](@ref).
"""
function modification_factor end

"""
    set_modification_factor!(ens, logf)

Overwrite the Wang-Landau [`modification_factor`](@ref) `ln f`.
"""
function set_modification_factor! end

# Optional visit hooks used by the two-argument accept! of the Metropolis-Hastings engine.
# Ensembles that need histogram/visit bookkeeping (multicanonical) specialize these.
@inline should_record_visit(ens) = false
@inline record_visit!(_ens, _arg_vis) = nothing
