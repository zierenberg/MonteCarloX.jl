#### How an adaptive log-weight turns statistics into weights ####
#
# The protocols differ along two axes only: WHEN the table changes — on every accepted visit
# (Wang-Landau, SAMC) or in a batch at the end of an iteration (multicanonical) — and the GAIN
# applied. SAMC is Wang-Landau with a vanishing gain; 1/t-WL is another gain. Nothing else about
# the method changes, which is why they are protocols rather than types.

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
    Multicanonical(n; mode = :simple, smooth_window = 0)

Berg-Neuhaus iterative refinement: sample under the current weights, then reshape them from the
recorded histogram. `:simple` is `W -= ln H`; `:recursive` accumulates precision-weighted
statistics across iterations (Berg 1996, Janke 1998). `n` is the number of bins.
"""
mutable struct Multicanonical <: AbstractProtocol
    mode          :: Symbol
    smooth_window :: Int
    d_logweight   :: Vector{Float64}   # n-1: W[k+1] - W[k]
    log_cumweight :: Vector{Float64}   # n-1: cumulative statistical weight per transition
end

Multicanonical(n::Integer; mode::Symbol = :simple, smooth_window::Integer = 0) =
    Multicanonical(mode, Int(smooth_window), Vector{Float64}(undef, max(n - 1, 0)), fill(-Inf, max(n - 1, 0)))

"""
    WangLandau(; logf = 1.0, power = 0.5, rebase = true)

On-the-fly refinement: every accepted visit lowers that bin's weight by `logf`, and each
iteration shrinks `logf` by `power`. `rebase` shifts the visited entries so their minimum is
zero.
"""
mutable struct WangLandau <: AbstractProtocol
    logf   :: Float64
    power  :: Float64
    rebase :: Bool
end

WangLandau(; logf::Real = 1.0, power::Real = 0.5, rebase::Bool = true) =
    WangLandau(Float64(logf), Float64(power), rebase)

@inline onvisit!(p::WangLandau, table, x) = (table[x] -= p.logf; nothing)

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
@inline onvisit!(p::SAMC, table, x) = (p.t += 1; table[x] -= gain(p); nothing)

"""
    modification_factor(protocol)

Current gain: `logf` for [`WangLandau`](@ref), `γ_t` for [`SAMC`](@ref).
"""
@inline modification_factor(p::WangLandau) = p.logf
@inline modification_factor(p::SAMC) = gain(p)

@inline function set_modification_factor!(p::WangLandau, logf::Real)
    p.logf = Float64(logf)
    return p
end
