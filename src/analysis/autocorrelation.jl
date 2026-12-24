"""
    autocorrelation_time(samples; max_lag = nothing, c = 5.0, positive_sequence = true)
    autocorrelation_time(traces; min_points = 2, kwargs...) -> Vector{Float64}

Integrated autocorrelation time of a scalar trace, ``\\tau_\\mathrm{int} = 1/2 + \\sum_{t \\ge 1}
C(t)`` with ``C`` the normalized autocorrelation function. In this convention an uncorrelated
trace gives `0.5`, and so does one with zero variance.

Three independent limits truncate the sum, since no single convention is universal:

- `max_lag`: a hard cap, in `1:length(samples) ÷ 2` (`nothing` uses the whole window).
- `c`: self-consistent windowing, stopping once `lag > c * tau` (Madras & Sokal). `c = Inf`
  switches it off.
- `positive_sequence`: stop at the first non-positive ``C(t)``. Set `false` to sum the whole
  window, which is right when the trace is not from a reversible chain, or when the negative
  lags carry signal rather than noise.

Over a vector of traces (what [`sort_samples`](@ref) returns): one value per trace, `NaN`
where a trace holds fewer than `min_points` samples, and `max_lag` capped per trace as well.
"""
function autocorrelation_time(samples::AbstractVector{<:Real};
                              max_lag::Union{Nothing,Integer}=nothing,
                              c::Real=5.0,
                              positive_sequence::Bool=true)
    n = length(samples)
    n >= 2 || throw(ArgumentError("autocorrelation_time requires at least 2 samples"))
    c > 0 || throw(ArgumentError("c must be positive"))

    lag_cap_max = n ÷ 2
    lag_cap = isnothing(max_lag) ? lag_cap_max : Int(max_lag)
    1 <= lag_cap <= lag_cap_max ||
        throw(ArgumentError("max_lag must satisfy 1 <= max_lag <= floor(length(samples)/2)"))

    x = Float64.(samples)
    μ = sum(x) / n
    centered = x .- μ

    C0 = dot(centered, centered) / n          # the normalization, C(0)
    C0 > 0 || return 0.5

    tau = 0.5
    @inbounds for lag in 1:lag_cap
        cov_lag = dot(view(centered, 1:(n - lag)), view(centered, (1 + lag):n)) / (n - lag)
        C = cov_lag / C0
        positive_sequence && C <= 0 && break
        tau_next = tau + C
        lag > c * tau_next && break
        tau = tau_next
    end

    return max(0.5, tau)
end

function autocorrelation_time(traces::AbstractVector{<:AbstractVector{<:Real}};
                              min_points::Integer=2,
                              max_lag::Union{Nothing,Integer}=nothing,
                              kwargs...)
    min_points >= 2 || throw(ArgumentError("min_points must be >= 2"))

    taus = fill(NaN, length(traces))
    @inbounds for (i, trace) in enumerate(traces)
        n = length(trace)
        n < min_points && continue
        lag_cap = isnothing(max_lag) ? nothing : min(Int(max_lag), n ÷ 2)
        lag_cap !== nothing && lag_cap < 1 && continue
        taus[i] = autocorrelation_time(trace; max_lag=lag_cap, kwargs...)
    end

    return taus
end
