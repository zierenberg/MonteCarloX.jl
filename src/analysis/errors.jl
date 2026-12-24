"""
    blocking(blocks) -> (; estimate, stderror)

Mean of the block means and their standard error. Blocks longer than the correlation time have
independent means, so no autocorrelation function is needed -- but they must be equally long,
since the means are weighted equally. Unequal blocks or a nonlinear statistic go to
[`jackknife`](@ref) instead.

`estimate` covers only the samples the blocks span, since [`block_samples`](@ref) may drop a
partial block. No bias correction is applied, hence no `naive` field.

It converges **from below** -- one sample per block gives exactly `sem` -- so doubling
`blocksize` until the answer settles is the check of block length, and neither resampling
estimator performs it.

Flyvbjerg & Petersen, J. Chem. Phys. **91**, 461 (1989).
"""
function blocking(blocks)
    lengths = map(length, blocks)
    length(lengths) >= 2 || throw(ArgumentError("blocking needs at least 2 blocks"))
    allequal(lengths) || throw(ArgumentError(
        "blocking weights block means equally, so the blocks must be the same length; " *
        "got lengths $(extrema(lengths)) — use block_samples, or jackknife for unequal blocks"))
    means = [mean(b) for b in blocks]
    return (; estimate = mean(means), stderror = sem(means))
end

#### Resampling ####

# Leave-one-out view: `f` sees an ordinary vector of blocks without the O(g²) copying that
# materializing `blocks[1:end .!= j]` for every j would cost.
struct DeleteOne{T,V<:AbstractVector{T}} <: AbstractVector{T}
    parent::V
    j::Int
end

Base.size(d::DeleteOne) = (length(d.parent) - 1,)
Base.IndexStyle(::Type{<:DeleteOne}) = IndexLinear()
Base.@propagate_inbounds Base.getindex(d::DeleteOne, i::Int) =
    d.parent[(i < d.j ? i : i + 1) + firstindex(d.parent) - 1]

# Samples carried by one deletable unit, which sets its weight in the delete-mj formula: a
# vector of samples, a pre-reduced number, or a tuple of aligned traces.
_blocksize(block::AbstractVector) = length(block)
_blocksize(::Number) = 1
function _blocksize(block::Union{Tuple,NamedTuple})
    sizes = map(_blocksize, Tuple(block))
    allequal(sizes) || throw(ArgumentError(
        "a block of several traces must hold the same number of samples in each, got $sizes"))
    return first(sizes)
end

"""
    jackknife(f, blocks; naive=f(blocks)) -> (; naive, estimate, stderror)

Jackknife estimate and error of a **nonlinear** statistic `f` -- a variance, cumulant, ratio or
fitted parameter. `f` is evaluated once on all blocks and once per block left out, and the
spread of those leave-one-out values is the error. A plain mean needs no resampling:
`sqrt(2 * autocorrelation_time(x)) * sem(x)`, or [`blocking`](@ref).

```julia
cv = jackknife(block_samples(E, k)) do blocks      # β² (⟨E²⟩ - ⟨E⟩²) / N
    Ē  = mean(mean, blocks)
    E² = mean(b -> mean(abs2, b), blocks)
    β^2 * (E² - Ē^2) / N
end
```

`naive` is `f` on all the data, `estimate` is bias-corrected, and a gap between them that is
large next to `stderror` means `f` is biased at this sample size. `f` may return a scalar or an
array, matched in shape by both. Pass `naive` to save one evaluation.

Blocks must be independent (see [`block_samples`](@ref)) and non-empty. **Unequal lengths are
exact** -- the delete-``m_j`` estimator weights each deleted unit by its share
``h_j = \\sum_k m_k / m_j`` and reduces to the textbook delete-1 formula for equal blocks -- so
the by-label blocks of [`sort_samples`](@ref) go in unpadded, with `f` written sample-weighted
(`sum(sum, blocks) / sum(length, blocks)`). A block may also be a tuple of aligned traces, to
block several observables together.

!!! note
    Consistent for smooth `f` only, not for order statistics such as a median, where deleting a
    block moves the estimate in jumps. Use [`bootstrap`](@ref) there.

Busing, Meijer & van Leeuwen, *Delete-m jackknife for unequal m*, Statistics and Computing
**9**, 3 (1999).
"""
function jackknife(f, blocks::AbstractVector; naive = f(blocks))
    g = length(blocks)
    g >= 2 || throw(ArgumentError("jackknife needs at least 2 blocks, got $g"))
    m = map(_blocksize, blocks)
    all(>(0), m) || throw(ArgumentError("empty blocks carry no samples; filter them out first"))

    h = sum(m) ./ m
    pseudo = [h[j] .* naive .- (h[j] - 1) .* f(DeleteOne(blocks, j)) for j in 1:g]

    estimate = sum(pseudo ./ h)
    variance = sum((p .- estimate) .^ 2 ./ (h_j - 1) for (p, h_j) in zip(pseudo, h)) / g

    return (; naive, estimate, stderror = sqrt.(variance))
end

"""
    bootstrap(f, rng, blocks, nresample=1000; naive=f(blocks))
        -> (; naive, estimate, stderror, resamples)

Bootstrap estimate and error of a statistic `f`: `nresample` collections of the same size are
drawn from `blocks` with replacement and `f` evaluated on each. `stderror` is their spread,
`estimate` the bias-corrected `2·naive - mean(resamples)`, and `resamples` holds every value, so
`quantile(resamples, (0.025, 0.975))` gives a percentile interval.

```julia
bootstrap(Xoshiro(42), block_samples(E, k), 2_000) do blocks
    median(reduce(vcat, blocks))
end
```

Use it where [`jackknife`](@ref) is inconsistent -- **order statistics** -- or when the sampling
distribution itself is wanted; otherwise prefer the jackknife, which is deterministic, needs `g`
rather than `nresample` evaluations, and is exact for unequal blocks.

Blocks must be independent (see [`block_samples`](@ref)). Whole blocks are drawn, so with
unequal lengths the resampled sample count varies and `f` must weight by what it is given
(`sum(sum, blocks) / sum(length, blocks)`) or the estimate shifts.
"""
function bootstrap(f, rng::AbstractRNG, blocks::AbstractVector, nresample::Integer = 1000;
                   naive = f(blocks))
    g = length(blocks)
    g >= 2 || throw(ArgumentError("bootstrap needs at least 2 blocks, got $g"))
    nresample >= 2 || throw(ArgumentError("nresample must be >= 2"))

    draw = Vector{Int}(undef, g)
    resamples = map(1:nresample) do _
        sample!(rng, eachindex(blocks), draw)
        return f(view(blocks, draw))
    end

    centre = mean(resamples)
    variance = sum(r -> (r .- centre) .^ 2, resamples) ./ (nresample - 1)
    return (; naive, estimate = 2 .* naive .- centre, stderror = sqrt.(variance), resamples)
end

# A lazy block source (a `zip`, or `Iterators.partition`) is not indexable; materialize it once.
jackknife(f, blocks; kwargs...) = jackknife(f, collect(blocks); kwargs...)
bootstrap(f, rng::AbstractRNG, blocks, nresample::Integer = 1000; kwargs...) =
    bootstrap(f, rng, collect(blocks), nresample; kwargs...)
