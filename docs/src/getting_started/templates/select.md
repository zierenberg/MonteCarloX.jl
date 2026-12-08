# Candidate-selection template

Heat bath draws a local state from its conditional distribution. The model supplies the
system's local states and applies the returned state. `nothing` means the current state was
selected again.

```julia
using Random, StatsBase, MonteCarloX, MCXSpins

function main()
    sys = IsingSystem([16, 16])
    init!(sys, :random; rng = Xoshiro(1))
    alg = HeatBathAlgorithm(Xoshiro(2), BoltzmannEnsemble(β = 0.4))

    for _ in 1:100, i in eachindex(sys.spins)
        spin_flip!(sys, alg, i) # the system update calls select! and applies its result
    end
    return energy(sys)
end

main()
```

For a system implementing the local-state interface directly, the update has this shape:

```julia
s = select!(alg, sys, i)
isnothing(s) || modify!(sys, i, s)
```
