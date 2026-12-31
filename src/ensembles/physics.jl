function _inverse_temperature(beta, β, T)
    beta === nothing || β === nothing ||
        throw(ArgumentError("specify only one of `beta` or `β`"))
    b = beta === nothing ? β : beta
    (b === nothing) == (T === nothing) &&
        throw(ArgumentError("specify exactly one of `beta`/`β` or `T`"))
    return b === nothing ? inv(float(T)) : float(b)
end

"""
    BoltzmannEnsemble([obs=:E]; beta|β|T)
    CanonicalEnsemble([obs=:E]; beta|β|T)

The canonical ensemble (alt. Boltzmann ensemble) returns a `LinearLogWeight(obs, -β)`. The
parameter is stored as a float whatever it was given as, so re-pointing a sampler at a new one
(`sampler.logweight = BoltzmannEnsemble(β = βs[k])`, as population annealing does each step)
preserves the sampler's type and costs no allocation.
"""
BoltzmannEnsemble(obs::Symbol=:E; beta=nothing, β=nothing, T=nothing) =
    LinearLogWeight(obs, -_inverse_temperature(beta, β, T))

CanonicalEnsemble(obs::Symbol=:E; beta=nothing, β=nothing, T=nothing) =
    BoltzmannEnsemble(obs; beta, β, T)
@doc (@doc BoltzmannEnsemble) CanonicalEnsemble

"""
    MicrocanonicalEnsemble([obs=:E]; center, halfwidth=0)

Constrain state to a shell of width `2*halfwidth` around `center` in the observable `obs`. The log-weight is
`BoxLogWeight(obs, center - halfwidth, center + halfwidth)`, i.e., flat inside and forbidden outside.
The default is the exact shell `obs == center`, which is what a discrete spectrum wants; a continuous
one needs a `halfwidth`, since exact float equality is never satisfied.
The initial state is assumed to lie within the shell.
"""
MicrocanonicalEnsemble(obs::Symbol=:E; center::Real, halfwidth::Real=zero(center)) =
    BoxLogWeight(obs, center - halfwidth, center + halfwidth)

"""
    GrandCanonicalEnsemble(; beta|β|T, mu|μ)

The grand-canonical ensemble has a log-weight of `-βE + βμN`, with default named observables `:E` and `:N`.
Important: Insertion/deletion moves may result in an asymmetric proposal probability, which must be corrected for in the acceptance probability (see `correction` keyword in [`accept!`](@ref)).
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

"""
    MulticanonicalEnsemble([obs,] bins; init=0.0, boundary=NegInfBoundary())

Flat-histogram ensemble learned iteratively (Berg-Neuhaus): sample under the current weights,
then [`adapt!`](@ref) reshapes them from the recorded histogram and [`reset!`](@ref) clears the histogram between iterations. 
`bins` is whatever a [`BinnedObject`](@ref) accepts; seed the weights with a first estimate
afterwards via [`set_values!`](@ref).

Can be added as a bias, but preferred to replace log-weight entirely (converges to -log(density of states)).
"""
function MulticanonicalEnsemble(obs::Symbol, bins; init::Real = 0.0,
                                boundary::AbstractBoundary = NegInfBoundary())
    bo = BinnedObject(bins, float(init); boundary)
    return AdaptiveLogWeight(obs, bo, zero(bo),
                             Multicanonical(length(values(bo))))
end
MulticanonicalEnsemble(bins; kwargs...) = MulticanonicalEnsemble(DEFAULT_OBSERVABLE, bins; kwargs...)

"""
    WangLandauEnsemble([obs,] bins; init=0.0, logf=1.0, power=0.5, boundary=NegInfBoundary())

Flat-histogram ensemble learned on the fly (Wang-Landau 2001): every accepted visit lowers that
bin by `logf`, and each [`adapt!`](@ref) shrinks `logf` by `power`.
"""
function WangLandauEnsemble(obs::Symbol, bins; init::Real = 0.0, logf::Real = 1.0,
                            power::Real = 0.5,
                            boundary::AbstractBoundary = NegInfBoundary())
    bo = BinnedObject(bins, float(init); boundary)
    return AdaptiveLogWeight(obs, bo, zero(bo), WangLandau(; logf, power))
end
WangLandauEnsemble(bins; kwargs...) = WangLandauEnsemble(DEFAULT_OBSERVABLE, bins; kwargs...)

"""
    SAMCEnsemble([obs,] bins; init=0.0, t0=1000.0, ζ=1.0, boundary=NegInfBoundary())

Stochastic-approximation ensemble (Liang 2007): Wang-Landau with the gain `t₀/max(t₀, tᶻ)`
decaying on its own schedule, so no flatness test and no iteration boundary are needed.
"""
function SAMCEnsemble(obs::Symbol, bins; init::Real = 0.0, t0::Real = 1000.0, ζ::Real = 1.0,
                      boundary::AbstractBoundary = NegInfBoundary())
    bo = BinnedObject(bins, float(init); boundary)
    return AdaptiveLogWeight(obs, bo, zero(bo), SAMC(; t0, ζ))
end
SAMCEnsemble(bins; kwargs...) = SAMCEnsemble(DEFAULT_OBSERVABLE, bins; kwargs...)
