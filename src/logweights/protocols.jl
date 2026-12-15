abstract type AbstractProtocol end

function Base.:(==)(a::T, b::T) where {T<:AbstractProtocol}
    all(getfield(a, f) == getfield(b, f) for f in fieldnames(T))
end

"""
    onvisit!(protocol, table, x)

Per-visit table update. A no-op for batch protocols.
"""
@inline onvisit!(::AbstractProtocol, _table, _x) = nothing

"""
    Multicanonical(n)

Berg-Neuhaus iterative refinement over `n` bins: sample under the current weights, then reshape
them from the recorded histogram. 

# Fields
- `d_logweight`: the `n-1` slopes `W[k+1] - W[k]`
- `log_cumweight`: the `n-1` cumulative statistical weights per transition, in log space
"""
mutable struct Multicanonical <: AbstractProtocol
    d_logweight   :: Vector{Float64}
    log_cumweight :: Vector{Float64}
end

Multicanonical(n::Integer) =
    Multicanonical(Vector{Float64}(undef, max(n - 1, 0)), fill(-Inf, max(n - 1, 0)))

"""
    WangLandau(; logf = 1.0, power = 0.5)

On-the-fly refinement: every accepted visit lowers that bin's weight by `logf`, and each
[`adapt!`](@ref) shrinks `logf` by `power` and rebases the sampled entries so their minimum is
zero — housekeeping against the drift of per-visit decrements, switched off there with
`rebase = false`.
"""
mutable struct WangLandau <: AbstractProtocol
    logf  :: Float64
    power :: Float64
end

WangLandau(; logf::Real = 1.0, power::Real = 0.5) = WangLandau(Float64(logf), Float64(power))

@inline onvisit!(p::WangLandau, table, x) =
    (_update_bin!(v -> v - p.logf, table, x); nothing)

"""
    SAMC(; t0 = 1000.0, ζ = 1.0)

Stochastic approximation (Liang 2007): Wang-Landau with the gain `γ_t = t₀ / max(t₀, tᶻ)`
decaying on its own schedule, so there is no flatness test and no iteration boundary —
convergence follows from the Robbins-Monro conditions rather than from a stopping rule.
"""
mutable struct SAMC <: AbstractProtocol
    t0 :: Float64
    ζ  :: Float64
    t  :: Int
end

SAMC(; t0::Real = 1000.0, ζ::Real = 1.0) = SAMC(Float64(t0), Float64(ζ), 0)

@inline gain(p::SAMC) = p.t0 / max(p.t0, Float64(p.t)^p.ζ)
@inline onvisit!(p::SAMC, table, x) =
    (p.t += 1; _update_bin!(v -> v - gain(p), table, x); nothing)

@inline gain(p::WangLandau) = p.logf

@inline function set_gain!(p::WangLandau, logf::Real)
    p.logf = Float64(logf)
    return p
end
