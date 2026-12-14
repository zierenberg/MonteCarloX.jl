#### Named ensembles ####
#
# Physics names for particular log-weights. Each is a constructor, never a type: the name says
# which ensemble you meant, the returned object says the mechanism. A preset knows its own
# coordinate (:E), and an optional leading Symbol overrides it.
#
# Every parameter is keyword-only and required. A positional form would let BoltzmannEnsemble(2)
# read as either beta or temperature, and silently sample the wrong distribution.

function _inverse_temperature(beta, β, T)
    beta === nothing || β === nothing ||
        throw(ArgumentError("specify only one of `beta` or `β`"))
    b = beta === nothing ? β : beta
    (b === nothing) == (T === nothing) &&
        throw(ArgumentError("specify exactly one of `beta`/`β` or `T`"))
    return b === nothing ? inv(T) : b
end

"""
    BoltzmannEnsemble([obs=:E]; beta|β|T)

Canonical ensemble: `LinearLogWeight(obs, -β)`.
"""
BoltzmannEnsemble(obs::Symbol=:E; beta=nothing, β=nothing, T=nothing) =
    LinearLogWeight(obs, -_inverse_temperature(beta, β, T))

"""
    MicrocanonicalEnsemble([obs=:E]; center, halfwidth)

Observable shell `center ± halfwidth`:
`BoxLogWeight(obs, center - halfwidth, center + halfwidth)`. Flat inside, forbidden outside, so
the chain must start inside the shell — see [`validate`](@ref).
"""
MicrocanonicalEnsemble(obs::Symbol=:E; center::Real, halfwidth::Real) =
    BoxLogWeight(obs, center - halfwidth, center + halfwidth)

"""
    GrandCanonicalEnsemble(; beta|β|T, mu|μ)

Grand-canonical log-weight `-βE + βμN`, with named observables `:E` and `:N`.
The caller supplies any measure and proposal corrections required by its state
representation and insertion/deletion moves.
"""
function GrandCanonicalEnsemble(; beta=nothing, β=nothing, T=nothing,
                                  mu=nothing, μ=nothing)
    b = _inverse_temperature(beta, β, T)
    mu === nothing || μ === nothing || throw(ArgumentError("specify only one of `mu` or `μ`"))
    m = mu === nothing ? μ : mu
    m === nothing && throw(ArgumentError("specify the chemical potential `mu`/`μ`"))
    return LinearLogWeight(:E, -b) + LinearLogWeight(:N, b * m)
end

#### Generalized ensembles ####
#
# Each is an AdaptiveLogWeight: binned log-weights, histogram, and a protocol.

"""
    MulticanonicalEnsemble([obs,] bins; init=0.0, mode=:simple, smooth_window=0, warn_overwrite=true)

Flat-histogram ensemble learned iteratively (Berg-Neuhaus): sample under the current weights,
then `adapt!` reshapes them from the recorded histogram, and `reset!` clears it
between iterations. The converged weights are `-ln g` up to a constant.
"""
function MulticanonicalEnsemble(obs::Symbol, bins; init::Real = 0.0, mode::Symbol = :simple,
                                smooth_window::Integer = 0, warn_overwrite::Bool = true)
    t = bins isa BinnedLogWeight ? bins :
        BinnedLogWeight(obs, bins isa BinnedObject ? bins :
                             BinnedObject(bins, float(init); boundary = NegInfBoundary()))
    n = length(values(t))
    return AdaptiveLogWeight(t, zero(t.logweight),
                             Multicanonical(n; mode, smooth_window); warn_overwrite)
end
MulticanonicalEnsemble(bins; kwargs...) = MulticanonicalEnsemble(DEFAULT_OBSERVABLE, bins; kwargs...)

# Explicit histogram buffer, e.g. to share or pre-seed it.
function MulticanonicalEnsemble(obs::Symbol, logweight::BinnedObject, histogram::BinnedObject;
                                mode::Symbol = :simple, smooth_window::Integer = 0,
                                warn_overwrite::Bool = true)
    t = BinnedLogWeight(obs, logweight)
    return AdaptiveLogWeight(t, histogram,
                             Multicanonical(length(values(t)); mode, smooth_window); warn_overwrite)
end
MulticanonicalEnsemble(logweight::BinnedObject, histogram::BinnedObject; kwargs...) =
    MulticanonicalEnsemble(DEFAULT_OBSERVABLE, logweight, histogram; kwargs...)

"""
    WangLandauEnsemble([obs,] bins; init=0.0, logf=1.0, power=0.5, rebase=true, boundary=ErrorBoundary())

Flat-histogram ensemble learned on the fly (Wang-Landau 2001): every accepted visit lowers that
bin by `logf`, and each `adapt!` shrinks `logf` by `power`.
"""
function WangLandauEnsemble(obs::Symbol, bins; init::Real = 0.0, logf::Real = 1.0,
                            power::Real = 0.5, rebase::Bool = true,
                            boundary::AbstractBoundary = ErrorBoundary(), warn_overwrite::Bool = true)
    t = bins isa BinnedLogWeight ? bins :
        BinnedLogWeight(obs, bins isa BinnedObject ? bins :
                             BinnedObject(bins, float(init); boundary = boundary))
    return AdaptiveLogWeight(t, zero(t.logweight),
                             WangLandau(; logf, power, rebase); warn_overwrite)
end
WangLandauEnsemble(bins; kwargs...) = WangLandauEnsemble(DEFAULT_OBSERVABLE, bins; kwargs...)

"""
    SAMCEnsemble([obs,] bins; init=0.0, t0=1000.0, ζ=1.0, boundary=ErrorBoundary())

Stochastic-approximation ensemble (Liang 2007): Wang-Landau with the gain `t₀/max(t₀, tᶻ)`
decaying on its own schedule, so no flatness test and no iteration boundary are needed.
"""
function SAMCEnsemble(obs::Symbol, bins; init::Real = 0.0, t0::Real = 1000.0, ζ::Real = 1.0,
                      boundary::AbstractBoundary = ErrorBoundary(), warn_overwrite::Bool = true)
    t = bins isa BinnedLogWeight ? bins :
        BinnedLogWeight(obs, bins isa BinnedObject ? bins :
                             BinnedObject(bins, float(init); boundary = boundary))
    return AdaptiveLogWeight(t, zero(t.logweight), SAMC(; t0, ζ); warn_overwrite)
end
SAMCEnsemble(bins; kwargs...) = SAMCEnsemble(DEFAULT_OBSERVABLE, bins; kwargs...)
