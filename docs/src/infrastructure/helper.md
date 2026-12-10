# Helper Utilities
This page groups lower-level tools used by samplers and model packages.

## RNG helper
`MutableRandomNumbers` is a lightweight utility for deterministic random-number
replay and control in workflows that need mutable RNG-like streams.
```@docs
MutableRandomNumbers
reset!(rng::MutableRandomNumbers, index::Int)
```

## Binned objects
A `BinnedObject` carries a binning and one value per bin; tabulated log-weights and
visit histograms are both built on it.
```@docs
BinnedObject
DiscreteBinning
ContinuousBinning
ArbitraryContinuousBinning
AbstractBoundary
ErrorBoundary
NegInfBoundary
ZeroBoundary
get_centers(bo::BinnedObject, dim::Int=1)
get_edges
get_values(bo::BinnedObject)
set!
support
split_support
Base.zero(lw::BinnedObject)
```

## Parallel backends
A backend says how many workers there are; a [`Population`](@ref) says how many members.
```@docs
ThreadsBackend
MPIBackend
init
```

## Step size
```@docs
AdaptiveStep
step_size
adapt!
reset!(a::AdaptiveStep)
```

## Monitoring
```@docs
flatness
Roundtrips
update!(rt::Roundtrips, x::Real)
```

## Numeric support
```@docs
log_sum
binary_search
MonteCarloX.logistic
kldivergence
```
