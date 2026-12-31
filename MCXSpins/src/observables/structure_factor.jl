_lattice_dims(sys::SpinSystem) = geometry(sys) isa NTuple{N,Int} where N ? geometry(sys) :
    error("lattice observable requires dims-tuple geometry; got $(typeof(geometry(sys)))")

"""
    structure_factor(sys, d) -> Float64

Static structure factor `|Σ_j σ_j e^{i k·r_j}|²` at the smallest nonzero wavevector along axis
`d` of a periodic hypercubic lattice (`k = 2π/L_d`), and `0` for `L_d < 2`.
"""
function structure_factor(sys::SpinSystem, d::Int)
    dims = _lattice_dims(sys)
    L = dims[d]
    L < 2 && return 0.0
    stride = d == 1 ? 1 : prod(dims[1:d-1])
    k = 2π / L
    c = 0.0
    s = 0.0
    @inbounds for site in eachindex(sys.spins)
        x = ((site - 1) ÷ stride) % L
        σ = Int(sys.spins[site])
        c += σ * cos(k * x)
        s += σ * sin(k * x)
    end
    return c^2 + s^2
end
