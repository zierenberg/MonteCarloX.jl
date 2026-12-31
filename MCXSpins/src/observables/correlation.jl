"""
    correlation_length(sys) -> Float64

Second-moment correlation length `ξ = (1/2sin(π/L)) √(S(0)/S(k_min) − 1)` with `S(0) = (Σσ)²`,
averaged over the lattice axes. Returns `0` where the structure factor vanishes, so uniform
configurations give `0` rather than a spurious large `ξ`.
"""
function correlation_length(sys::SpinSystem)
    dims = _lattice_dims(sys)
    S0 = float(magnetization(sys))^2
    # A vanishing S(k) surfaces as O((N·eps)²) > 0 through the Fourier sums' roundoff.
    tol = (4 * length(sys.spins) * eps())^2
    acc = 0.0
    n = 0
    for d in eachindex(dims)
        L = dims[d]
        L < 2 && continue
        Sk = structure_factor(sys, d)
        Sk <= tol && continue
        acc += sqrt(max(S0 / Sk - 1, 0.0)) / (2 * sin(π / L))
        n += 1
    end
    return n > 0 ? acc / n : 0.0
end
