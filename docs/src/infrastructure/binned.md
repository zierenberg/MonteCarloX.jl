# Binned data

A [`BinnedObject`](@ref) is a binning plus one value per bin, and a policy for what happens
outside. One container, three jobs:

| Used as | Values are | Appears in |
|---|---|---|
| a tabulated log-weight | log-weights | [`BinnedLogWeight`](@ref), [`MulticanonicalEnsemble`](@ref), [`WangLandauEnsemble`](@ref) |
| a histogram | counts | a [`Measurement`](measurements.md) container, [`wham`](@ref) input |
| a known density | a log-DOS | `logdos_exact_ising2D`, [`reweight`](@ref) input |

It is documented here rather than with any one of them because all three share it: the
[targets](../algorithms/targets.md) build on it, [reweighting](reweighting.md) consumes it,
and [`flatness`](@ref) measures it.

## Construction

```@example binned
using MonteCarloX, StatsBase # hide
L = 4 # hide
BinnedObject(0:10, 0.0)                                 # discrete: 11 bins, one per value
BinnedObject(0.0:0.5:5.0, 0.0)                          # continuous: 10 bins between the edges
BinnedObject((0:5, 0:5), 0.0)                           # 2D, one value per cell
BinnedObject(-2L^2:4:2L^2, 0.0)                         # an Ising energy spectrum
nothing # hide
```

The first argument is the domain, the second the initial value every bin starts at. A range
of integers is read as **discrete** — each grid point is its own bin and the bin centres are
exactly the attainable values, so an Ising energy or a particle number is represented without
rounding. A float range is read as **continuous** — the numbers are edges, bin `i` covering
`[edgeᵢ, edgeᵢ₊₁)`, so there is one fewer bin than there are edges. Force either reading with
`interpretation = :discrete` or `:continuous`. Uniform bins give `O(1)` lookup; passing a
vector of unequal widths (a coarse bulk and a finely resolved tail) falls back to a binary
search.

## The boundary policy

This is the part worth reading twice. What happens outside the domain is fixed **by the
object**, not by the call site, so a weight that must forbid the outside and a histogram that
may ignore it cannot be confused with one another.

| Boundary | Read | Write | For |
|---|---|---|---|
| [`ErrorBoundary`](@ref) *(default)* | throws `BoundsError` | throws | a table whose bins the walker must not silently leave |
| [`NegInfBoundary`](@ref) | `-Inf` | ignored | a log-weight that forbids the outside — a hard window |
| [`ZeroBoundary`](@ref) | `zero(T)` | ignored | a histogram that does not count what falls outside |

The default is strict on purpose: an out-of-domain write is usually a bug — a walker that
left its window, or a spectrum bound that was off by one bin — and the first run should say
so rather than quietly drop samples. Choose a permissive boundary when dropping really is
the intent:

```@example binned
E = (-2L^2):4:(2L^2) # hide
BinnedObject(E, 0.0; boundary = NegInfBoundary())        # windowed Wang–Landau weight
BinnedObject(-2L^2:4:2L^2, 0; boundary = ZeroBoundary()) # replica histogram, outside ignored
nothing # hide
```

`NegInfBoundary` is what turns a binned log-weight into a window, which is how a
[replica-exchange Wang–Landau](../algorithms/catalogue/wang_landau.md) run confines each
walker to its own energy range. [`split_domain`](@ref) cuts a spectrum into exactly such
overlapping windows:

```@example binned
spectrum = (-2L^2):4:(2L^2)
windows  = [WangLandauEnsemble(w; boundary = NegInfBoundary())
            for w in split_domain(spectrum, 4, 0.8)]
nothing # hide
```

The pieces are a *cover*, not a partition: consecutive windows share a fraction `overlap` of
their width, which is what later lets [`wham`](@ref) stitch the per-window densities together.

## Reading and writing

```@example binned
bo, x, v = BinnedObject(0:10, 0.0), 3, 1.5 # hide
xs, bins = [0.5, 0.5, 2.5], 0:3 # hide
a, b = BinnedObject(0:3, 0.0), BinnedObject(0:3, 0.0) # hide
bo[x]                 # value at coordinate x (not bin index)
bo[x] = v             # set it
push!(bo, x)          # increment the bin containing x — histogram use
empty!(bo)            # zero the values, keep the binning
values(bo)            # the raw value array
centers(bo)           # bin centres — the coordinate each value belongs to
bin_edges(bo)         # bin edges
domain(bo)            # the coordinate domain the centres span
zero(bo)              # a same-binning object with zeroed values
similar(bo, Bool)     # a same-binning object with another element type, zeroed
fit(BinnedObject, xs, bins)   # count samples into bins
mergewith!(+, a, b)   # fold b's values into a — pool two histograms, union two masks
nothing # hide
```

Indexing is by **coordinate**, not by bin index: `bo[-96.0]` reads the bin that contains the
energy ``-96``. `centers` is the vector to plot against, and for discrete bins it is exactly
the set of attainable values. For an N-dimensional object, `centers` and `domain` return one
vector per axis and `push!` takes a tuple of coordinates.

## Relation to `StatsBase.Histogram`

Both are available and they split the work:

- **`BinnedObject`** is the input side — the binning you hand to a target, and the
  histogram type [`wham`](@ref) consumes.
- **`StatsBase.Histogram`** is the output side — `Histogram(sampler)` exposes an adaptive
  target's own visit histogram as a `StatsBase.Histogram`, so `plot(Histogram(sampler))`
  works through the existing recipe and `.weights` / `.edges` read as expected.

Either serves as a [`Measurement`](measurements.md) container, since both support `push!`
and `empty!`.

## API reference

```@docs
BinnedObject
centers
bin_edges
domain(bo::BinnedObject, dim::Int)
values(bo::BinnedObject)
Base.push!(bo::BinnedObject{1,T}, x::Real) where {T}
Base.empty!(bo::BinnedObject)
Base.zero(lw::BinnedObject)
Base.similar(bo::BinnedObject, ::Type{S}) where {S<:Real}
Base.mergewith!(op, a::BinnedObject, bs::BinnedObject...)
StatsBase.fit(::Type{BinnedObject}, samples, bins)
split_domain
```

### Binnings

```@docs
MonteCarloX.AbstractBin
MonteCarloX.DiscreteBinning
MonteCarloX.ContinuousBinning
MonteCarloX.ArbitraryContinuousBinning
```

### Boundaries

```@docs
AbstractBoundary
ErrorBoundary
NegInfBoundary
ZeroBoundary
```
