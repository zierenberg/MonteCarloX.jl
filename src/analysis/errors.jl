"""
    block_samples(samples, blocksize) -> Vector{<:SubArray}

Cut a trace into contiguous blocks of `blocksize` samples, as views:

```julia
bs = block_samples(E, 16 * ceil(Int, tau_int(E)))
blocking(bs); jackknife(f, bs); bootstrap(f, rng, bs)
```

Blocking is what makes the deleted or resampled units independent, so the blocks must be long
compared to [`tau_int`](@ref) — ``\\gtrsim 10\\,\\tau_\\mathrm{int}`` with at least ~20 blocks is
the usual compromise. Shorter, and every estimator built on them understates the error by
roughly ``\\sqrt{2\\tau_\\mathrm{int}}``; check by doubling `blocksize` and seeing whether
[`blocking`](@ref) still grows.

A partial block is **dropped**, since its mean carries more variance than the others and would
bias estimators that weight blocks equally. The blocks are aligned to the **end** of the trace,
so the dropped `length(samples) % blocksize` samples come off the front: whatever residual
thermalization bias a chain carries decays along it, making the tail the part worth keeping.

See [`group_samples`](@ref) for the by-label sibling, whose blocks are unequal in length.
"""
function block_samples(samples::AbstractVector, blocksize::Integer)
    blocksize >= 1 || throw(ArgumentError("blocksize must be >= 1, got $blocksize"))
    g = length(samples) ÷ blocksize
    g >= 2 || throw(ArgumentError(
        "blocksize = $(blocksize) leaves $g blocks of $(length(samples)) samples; need at least 2"))
    start = lastindex(samples) - g * blocksize + 1        # back-aligned: drop the oldest samples
    return [view(samples, (start + (j - 1) * blocksize):(start + j * blocksize - 1)) for j in 1:g]
end

"""
    blocking(blocks) -> (; estimate, stderror)

Blocking (binning) estimate of a mean and its error: the mean of the block means, and their
standard error ``\\sigma_{\\bar A} = \\mathrm{sem}(\\bar A_1, \\dots, \\bar A_g)``. Blocks
longer than the correlation time have independent means, so no autocorrelation function is
needed.

`estimate` covers the samples the blocks span, which is what the error belongs to — it is not
the mean of the whole trace when [`block_samples`](@ref) has dropped a partial block. There is
no `naive` field: blocking applies no bias correction.

It converges **from below** — one sample per block gives exactly `sem`, too small by
``\\sqrt{2\\tau_\\mathrm{int}}`` — so doubling `blocksize` until the answer settles is the test of
a block length that the resampling estimators depend on and do not perform.

Blocks must be equally long, since their means are weighted equally; [`jackknife`](@ref) takes
the unequal blocks of [`group_samples`](@ref), and also any nonlinear statistic — evaluating one
per block instead biases it by O(1/`blocksize`).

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

Jackknife estimate and error of a statistic `f` over a collection of `blocks`: `f` is evaluated
once on all of them and once per block with that block left out, and the spread of those
leave-one-out values gives the error.

```julia
cv = jackknife(block_samples(E, k)) do blocks      # β² (⟨E²⟩ - ⟨E⟩²) / N
    Ē  = mean(mean, blocks)
    E² = mean(b -> mean(abs2, b), blocks)
    β^2 * (E² - Ē^2) / N
end
```

Use it for any **nonlinear** statistic — a variance, a cumulant, a ratio, a fitted parameter.
A mean needs no resampling: `sqrt(2 * tau_int(x)) * sem(x)`, or [`blocking`](@ref).

`naive` is `f` on all the data and `estimate` is bias-corrected; a gap between them that is
large compared to `stderror` means the statistic is biased at this sample size. `f` may return
a scalar or an array, which `estimate` and `stderror` match in shape. Pass `naive` when already
known, to save one evaluation.

Blocks must be independent (see [`block_samples`](@ref)) and non-empty. **Unequal lengths are
exact**, which is what sets this apart from [`blocking`](@ref): the estimator is the
delete-``m_j`` jackknife, weighting each deleted unit by its share ``h_j = \\sum_k m_k / m_j``
of the samples and reducing to the textbook delete-1 formula for equal blocks. So the by-label
blocks of [`group_samples`](@ref) go in unpadded — write `f` sample-weighted there
(`sum(sum, blocks) / sum(length, blocks)`). Several observables block together as tuples:

```julia
jackknife(collect(zip(block_samples(E, k), block_samples(M, k)))) do blocks
    mean(mean(e) for (e, _) in blocks) / mean(mean(m) for (_, m) in blocks)
end
```

!!! note
    Consistent for smooth `f` only — means, variances, ratios, cumulants — not for order
    statistics such as a median, where deleting a block moves the estimate in jumps. Use
    [`bootstrap`](@ref) there.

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
`estimate` the bias-corrected `2·naive - mean(resamples)`, and `resamples` holds every value,
so `quantile(resamples, (0.025, 0.975))` gives a percentile interval.

```julia
bootstrap(Xoshiro(42), block_samples(E, k), 2_000) do blocks
    median(reduce(vcat, blocks))
end
```

Prefer [`jackknife`](@ref) for smooth statistics: deterministic, `g` rather than `nresample`
evaluations, and exact for unequal blocks. Reach for the bootstrap where the jackknife is
inconsistent — **order statistics** — or when the sampling distribution itself is wanted.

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
