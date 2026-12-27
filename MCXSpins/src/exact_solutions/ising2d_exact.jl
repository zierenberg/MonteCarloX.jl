using DelimitedFiles: readdlm

const _DATA_DIR = normpath(joinpath(@__DIR__, "..", "..", "data", "exact_solutions"))

# Polynomial arithmetic on BigFloat coefficient vectors, index i ↔ xⁱ⁻¹.
_pshift(a, k) = vcat(zeros(BigFloat, k), a)
_ppow(a, k) = k == 0 ? BigFloat[1] : _pmul(a, _ppow(a, k - 1))
_psub(a, b) = _padd(a, -b)

function _padd(a, b)
    c = zeros(BigFloat, max(length(a), length(b)))
    for i in eachindex(a); c[i] += a[i] end
    for i in eachindex(b); c[i] += b[i] end
    return c
end

function _pmul(a, b)
    c = zeros(BigFloat, length(a) + length(b) - 1)
    for i in eachindex(a), j in eachindex(b)
        c[i + j - 1] = muladd(a[i], b[j], c[i + j - 1])
    end
    return c
end

"""
    _beale_gk(L) -> Vector{BigInt}

Coefficients `g[k+1] = g_k`, k = 0…L², of Beale's polynomial form of Kaufman's finite-lattice
partition function in the low-temperature variable x = e^{-2K},

    Z(K) = e^{2L²K} Σ_k g_k x^{2k},                                              Eq. (2)

so `g_k` counts the configurations lying 4k above the two ground states. Eqs. (10)–(12) are
evaluated as exact polynomial arithmetic in x: the only irrational inputs are the cos(πk/L), so
`BigFloat` at a few times L² bits reproduces the integer coefficients, and the round-off check
refuses to return silently corrupted ones.
"""
function _beale_gk(L::Int)
    iseven(L) || throw(ArgumentError(
        "Beale's Eqs. (12) as implemented require even L (got L = $L)"))
    m = n = L
    setprecision(BigFloat, 4m * n + 256) do
        β  = BigFloat[0, 2, 0, -2]                                  # 2x(1 − x²)        (10a)
        β² = _pmul(β, β)
        βᵐ = _ppow(β, m)

        # The pair (c_k², s_k²) for one angle θ = πk/n.                      (10g), (10h)
        function cs²(cosθ)
            α = _psub(BigFloat[1, 0, 2, 0, 1], cosθ * β)            # (1+x²)² − β cosθ  (10b)
            D = _psub(_pmul(α, α), β²)
            αᵖ = [BigFloat[1]]
            Dᵖ = [BigFloat[1]]
            for _ in 1:m;     push!(αᵖ, _pmul(αᵖ[end], α)) end
            for _ in 1:m ÷ 2; push!(Dᵖ, _pmul(Dᵖ[end], D)) end
            Σ = BigFloat[0]
            for j in 0:m ÷ 2                                     # Σ_j C(m,2j) Dʲ α^(m−2j)
                Σ = _padd(Σ, binomial(big(m), 2j) * _pmul(Dᵖ[j + 1], αᵖ[m - 2j + 1]))
            end
            return _padd(Σ, βᵐ) ./ big(2)^(m - 1), _psub(Σ, βᵐ) ./ big(2)^(m - 1)
        end

        u = _ppow(BigFloat[1, -1], m)                               # (1 − x)^m
        v = _ppow(BigFloat[1, 1], m)                                # (1 + x)^m
        c₀ = _padd(u, _pshift(v, m)); s₀ = _psub(u, _pshift(v, m))         # (10c), (10d)
        cₙ = _padd(v, _pshift(u, m)); sₙ = _psub(v, _pshift(u, m))         # (10e), (10f)

        cosθ(k) = cos(big(π) * k / n)
        Z₁ = BigFloat[1]; Z₂ = BigFloat[1]                             # antiperiodic     (12a), (12b)
        for k in 0:n ÷ 2 - 1
            c², s² = cs²(cosθ(2k + 1))
            Z₁ = _pmul(Z₁, c²); Z₂ = _pmul(Z₂, s²)
        end
        Z₃ = _pmul(c₀, cₙ); Z₄ = _pmul(s₀, sₙ)                   # periodic         (12c), (12d)
        for k in 1:n ÷ 2 - 1
            c², s² = cs²(cosθ(2k))
            Z₃ = _pmul(Z₃, c²); Z₄ = _pmul(Z₄, s²)
        end

        P = _padd(_padd(Z₁, Z₂), _padd(Z₃, Z₄)) ./ 2             # Σ_k g_k x^{2k}    (2), (11)
        δ = maximum(abs(p - round(p)) for p in P)
        δ < 1e-6 || error("L = $L: coefficient off integer by $δ — raise the precision")
        return [round(BigInt, P[2k + 1]) for k in 0:m * n]
    end
end

"Path of the tabulated log-density of states of the L×L lattice."
_logdos_path_ising2D(L::Integer; dir=_DATA_DIR) = joinpath(dir, "ising2D_$(L)x$(L).csv")

"""
    _logdos_write_ising2D(L; dir) -> path

Tabulate log g(E) over the accessible energies E = 4k − 2L² as `energy,logdos` and return the
path written. The coefficients are computed before the file is opened, so a rejected `L` never
leaves a partial table behind.
"""
function _logdos_write_ising2D(L::Integer; dir=_DATA_DIR)
    g = _beale_gk(Int(L))
    path = _logdos_path_ising2D(L; dir=dir)
    mkpath(dir)
    open(path, "w") do io
        println(io, "energy,logdos")
        for k in 0:L^2
            g[k + 1] > 0 && println(io, 4k - 2L^2, ",", Float64(log(BigFloat(g[k + 1]))))
        end
    end
    return path
end

"Read a tabulated log-density of states as `(energy, log g)` pairs."
function _logdos_read_ising2D(L::Integer; dir=_DATA_DIR)
    raw = readdlm(_logdos_path_ising2D(L; dir=dir), ',', skipstart=1)
    return [(Int(raw[i, 1]), Float64(raw[i, 2])) for i in axes(raw, 1)]
end

"""
    logdos_exact_ising2D(L; format=:binned, compute=false, dir)

Exact 2D Ising log-density of states for an `L×L` periodic lattice, read from the tabulated
`dir/ising2D_LxL.csv`, as a

  - `:binned` — `BinnedObject` on `-2L²:4:2L²`, forbidden energies set to `NaN` (default)
  - `:vector` — `Vector{Tuple{Int,Float64}}` at accessible energies only
  - `:dict`   — `Dict{Int,Float64}`

A lattice size without a table raises an error naming the fix: `compute=true` computes the
density of states (even `L` only; about a second at L = 20, 16 s at L = 32), writes the table,
and reads it back, so the cost is paid once.

The canonical distribution at β is plain reweighting:
`weights(reweight(logdos, -β .* centers(logdos)))`.

Follows P. D. Beale, *Exact Distribution of Energies in the Two-Dimensional Ising Model*,
Phys. Rev. Lett. **76**, 78 (1996), and reproduces the L = 32 coefficient
g₅₁₂ = 6.342873169×10³⁰⁶ printed there.
"""
function logdos_exact_ising2D(L::Integer; format::Symbol=:binned, compute::Bool=false,
                              dir=_DATA_DIR)
    format in (:binned, :vector, :dict) ||
        throw(ArgumentError("format must be :binned, :vector or :dict (got :$format)"))
    path = _logdos_path_ising2D(L; dir=dir)
    if !isfile(path)
        compute || error(
            "no tabulated logDOS for L = $L at $path; pass compute=true to generate it " *
            "(Beale's method, even L only, about a second at L = 20)")
        _logdos_write_ising2D(L; dir=dir)
    end
    data = _logdos_read_ising2D(L; dir=dir)
    format === :vector && return data
    format === :dict && return Dict(data)
    binned = BinnedObject(-2L^2:4:2L^2, NaN)
    for (E, logg) in data
        binned[E] = logg
    end
    return binned
end
