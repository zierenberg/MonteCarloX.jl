"""
    BoxLogWeight([obs,] lo, hi)

`0` inside `[lo, hi]`, `-Inf` outside consistent with the log of a box indicator.
`MicrocanonicalEnsemble(; center, halfwidth)` is this on `:E`.

Its delta rule returns the **new-state value**, not a difference, since `-Inf - (-Inf)` is
`NaN`. That is correct exactly while the chain starts inside the box, which the caller is
assumed to ensure.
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

@inline observable(::BoxLogWeight{name}) where {name} = name
@inline isinside(lw::BoxLogWeight, x) = lw.lo <= x <= lw.hi
@inline logweight(lw::BoxLogWeight, x) = isinside(lw, x) ? 0.0 : -Inf