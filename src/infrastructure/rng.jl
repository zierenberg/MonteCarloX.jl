import Random: rand, SamplerTrivial, CloseOpen12_64, CloseOpen01_64, BitInteger, UInt52Raw,
               CloseOpen12

"""
    MutableRandomNumbers([rng_base = default_rng()], size; mode = :static)
    MutableRandomNumbers([rng_base]; mode = :dynamic)

An RNG drawing from a stored vector of numbers that can be read and written like an array, so a
sequence can be replayed or edited. The vector is filled from `rng_base`, and draws then walk it
in order, reproducing exactly what `rng_base` would have given.

`mode` decides what happens once the vector is used up: `:static` throws, `:dynamic` extends it
from a copy of `rng_base`. A size without a mode is static; no size at all is dynamic and empty.

```julia
rng = MutableRandomNumbers(MersenneTwister(1234), 100)
rand(rng, 2) == rand(MersenneTwister(1234), 2)      # true

rng[3] = 0.2        # edit one draw
reset!(rng)         # replay the sequence from the start
```
"""
mutable struct MutableRandomNumbers <: AbstractRNG
    random_numbers::Vector{Float64}
    index_current::Int
    mode::Symbol
    rng_base::AbstractRNG

    function MutableRandomNumbers(rng_base::AbstractRNG, size::Int;
                                  mode::Symbol=:static)
        new(rand(rng_base, size), 0, mode, copy(rng_base))
    end
end
MutableRandomNumbers(size::Int; mode=:static) =
    MutableRandomNumbers(Random.default_rng(), size, mode=mode)
MutableRandomNumbers(rng; mode=:dynamic) = MutableRandomNumbers(rng, 0, mode=mode)
MutableRandomNumbers(; mode=:dynamic) = MutableRandomNumbers(Random.default_rng(), 0, mode=mode)

"""
    reset!(rng::MutableRandomNumbers, index = 0)

Rewind to `index`, so the next draw is the one after it. The default replays the whole stored
sequence.
"""
function reset!(r::MutableRandomNumbers, index::Int)
    r.index_current = index
    return r
end
reset!(r::MutableRandomNumbers) = reset!(r, 0)

Base.length(r::MutableRandomNumbers) = Base.length(r.random_numbers)
Base.getindex(r::MutableRandomNumbers, i::Int) = Base.getindex(r.random_numbers, i)

function Base.setindex!(r::MutableRandomNumbers, value::Real, i::Int)
    if 0 <= value < 1
        Base.setindex!(r.random_numbers, value, i)
    else
        throw(DomainError(value, "random numbers have to be in the domain [0,1)"))
    end
end

# take the next random number from the generator
function gen_rand01(r::MutableRandomNumbers)
    r.index_current += 1
    if checkbounds(Bool, r.random_numbers, r.index_current)
        return @inbounds r.random_numbers[r.index_current]
    else
        if r.mode == :dynamic
            push!(r.random_numbers, rand(r.rng_base))
            return @inbounds r.random_numbers[r.index_current]
        else
            throw(DomainError(r.index_current,
                "MutableRandomNumbers ran out of stored numbers in mode `:static`"))
        end
    end
end

#### Helpers ####

# Random's internal path generates in [1, 2) for floating-point precision, so the stored numbers
# are shifted to match it.
rand_inbounds(r::MutableRandomNumbers, ::CloseOpen12_64) = gen_rand01(r) + 1
rand_inbounds(r::MutableRandomNumbers, ::CloseOpen01_64=CloseOpen01_64()) =
    rand_inbounds(r, CloseOpen12()) - 1.0

rand_inbounds(r::MutableRandomNumbers, ::UInt52Raw{T}) where {T<:BitInteger} =
    reinterpret(UInt64, rand_inbounds(r, CloseOpen12())) % T

#### Generation ####

function rand(r::MutableRandomNumbers, x::SamplerTrivial{UInt52Raw{UInt64}})
    rand_inbounds(r, x[])
end
rand(r::MutableRandomNumbers, sp::SamplerTrivial{CloseOpen12_64}) = rand_inbounds(r, sp[])

# Integer draws are not supported: only the Float64 paths above are implemented.
