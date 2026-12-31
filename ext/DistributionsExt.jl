module DistributionsExt

# Bridge Distributions.jl into the ensemble/logweight protocol: a normalized
# `Distribution` acts as a source or target in `reweight` by exposing its `logpdf`
# as a logweight. Auto-loaded when both MonteCarloX and Distributions are present.

using MonteCarloX
using Distributions: Distribution, logpdf

MonteCarloX._as_logweight(d::Distribution) = FunctionLogWeight(x -> logpdf(d, x); dimension=length(d))

end # module DistributionsExt
