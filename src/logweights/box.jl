"""
    BoxLogWeight([obs,] lo, hi)

`0` inside `[lo, hi]`, `-Inf` outside — the log of a box indicator.
`MicrocanonicalEnsemble(; E, ΔE)` is this on `:E`.

Its delta rule returns the **new-state value**, not a difference, since `-Inf - (-Inf)` is
`NaN`. That is correct exactly while the chain starts inside the box, which
[`validate`](@ref) checks.
"""
struct BoxLogWeight{name,T<:Real} <: AbstractLogWeight
    lo::T
    hi::T
    function BoxLogWeight{name}(lo::Real, hi::Real) where {name}
        lo <= hi || throw(ArgumentError("empty box: lo = $lo > hi = $hi"))
        l, h = promote(lo, hi)
        return new{name,typeof(l)}(l, h)
    end
end

BoxLogWeight(obs::Symbol, lo::Real, hi::Real) = BoxLogWeight{obs}(lo, hi)
BoxLogWeight(lo::Real, hi::Real) = BoxLogWeight{DEFAULT_OBSERVABLE}(lo, hi)

@inline obsname(::BoxLogWeight{name}) where {name} = name
@inline isinside(lw::BoxLogWeight, x) = lw.lo <= x <= lw.hi
@inline logweight(lw::BoxLogWeight, x) = isinside(lw, x) ? 0.0 : -Inf
@inline delta_logweight(lw::BoxLogWeight, old, new) = logweight(lw, new)

"""
    validate(lw, x)

Check that `x` is a usable starting point. Boxes need the chain to start inside; everything
else accepts any `x`.
"""
validate(::AbstractLogWeight, _x) = nothing
validate(lw::BoxLogWeight, x) =
    isinside(lw, x) ? nothing : throw(ArgumentError(
        "the chain must start inside the box [$(lw.lo), $(lw.hi)]; got $x"))
validate(lw::CompositeLogWeight, x) = (foreach(t -> validate(t, x), terms(lw)); nothing)
