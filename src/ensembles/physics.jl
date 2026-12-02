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
    MicrocanonicalEnsemble([obs=:E]; E, ΔE)

Energy shell `E ± ΔE`: `BoxLogWeight(obs, E - ΔE, E + ΔE)`. Flat inside, forbidden outside, so
the chain must start inside the shell — see [`validate`](@ref).
"""
MicrocanonicalEnsemble(obs::Symbol=:E; E::Real, ΔE::Real) =
    BoxLogWeight(obs, E - ΔE, E + ΔE)

"""
    GrandCanonicalEnsemble(; beta|β|T, mu|μ, V)

`LinearLogWeight(:E, -β) + LinearLogWeight(:N, log(exp(β*μ)*V))`. The `-ln N!` term that
completes it is not built yet.
"""
function GrandCanonicalEnsemble(; beta=nothing, β=nothing, T=nothing,
                                  mu=nothing, μ=nothing, V::Real)
    b = _inverse_temperature(beta, β, T)
    mu === nothing || μ === nothing || throw(ArgumentError("specify only one of `mu` or `μ`"))
    m = mu === nothing ? μ : mu
    m === nothing && throw(ArgumentError("specify the chemical potential `mu`/`μ`"))
    return LinearLogWeight(:E, -b) + LinearLogWeight(:N, log(exp(b * m) * V))
end
