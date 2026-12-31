# Microcanonical

[`MicrocanonicalEnsemble`](@ref) constrains an observable to a shell instead of biasing it: the
log-weight is `0` inside and `-Inf` outside, so every allowed state is equally likely and no
state outside the shell is ever accepted. It is a [`BoxLogWeight`](@ref) on `:E`.

Where [`BoltzmannEnsemble`](@ref) answers *what does the system look like at this temperature*,
this answers *what does it look like at this energy* — the distribution of every other
observable within one energy shell, with temperature eliminated.

## Two things the shell requires

**Pass endpoints, never a bare delta.** A box is not linear, so a difference does not determine
the change: moving by `ΔE = +1` is allowed from the middle of the shell and forbidden at its
edge. [`accept!`](@ref) enforces this rather than guessing — the bare-delta form throws and
names the endpoint form.

**Start inside.** With `old` inside the shell `logweight(lw, old)` is `0`, so the acceptance
ratio reduces to the new state's value. Start *outside* and both ends give `-Inf`, making the
ratio `NaN` -- [`accept!`](@ref) refuses that rather than rejecting it, since a `NaN` ratio would
turn away every proposal and still report an acceptance rate of zero. A move from outside back
*into* the shell stays well defined and is taken; it is only outside-to-outside that has no
meaning.

## A shell with a known answer

Constrain the energy of a two-dimensional harmonic oscillator, ``E = (x^2 + y^2)/2``, to a shell.
The shell is an annulus, so the angle must come out uniform however the walker moves within it —
which is what makes this checkable:

```@example micro
using Random, StatsBase, MonteCarloX

energy(p) = (p[1]^2 + p[2]^2) / 2

E₀, halfwidth = 2.0, 0.2
shell = MicrocanonicalEnsemble(center = E₀, halfwidth = halfwidth)

rng = Xoshiro(42)
mcmc = MetropolisSampler(rng, shell)

function walk_shell(mcmc, rng, n)
    p = [sqrt(2 * E₀), 0.0]                   # on the shell by construction
    @assert abs(energy(p) - E₀) <= halfwidth  # start inside; outside-to-outside has no ratio
    angles, energies = Float64[], Float64[]
    for _ in 1:n
        q = p .+ 0.3 .* randn(rng, 2)
        accept!(mcmc, energy(p) => energy(q)) && (p = q)
        push!(angles, atan(p[2], p[1]))
        push!(energies, energy(p))
    end
    return angles, energies
end

angles, energies = walk_shell(mcmc, rng, 200_000)
acceptance_rate(mcmc)
```

The walker never leaves the shell —

```@example micro
extrema(energies)                               # inside [E₀ - halfwidth, E₀ + halfwidth]
```

— and the angle is flat on ``[-\pi, \pi]``:

```@example micro
counts = fit(Histogram, angles, range(-π, π; length = 13)).weights
extrema(counts ./ mean(counts))                 # 12 bins, each within ~10 % of flat
```

A uniform angle is the whole content of the microcanonical ensemble here: within one energy shell
nothing distinguishes one direction from another, and the sampler reproduces that without being
told. The residual spread is the chain's autocorrelation, not a bias — successive angles differ by
one small step, so 200 000 samples are worth far fewer independent ones. See
[error analysis](../../infrastructure/error_analysis.md) for what that costs an estimate.

### Why the shell is not thinner

`halfwidth = 0.2` on `E₀ = 2.0` is a 10 % band, not a razor-thin shell, and that is deliberate. The
annulus has radial thickness `halfwidth / r`, so an isotropic proposal of width ``\sigma`` is
accepted about `halfwidth / (r\sigma)` of the time, while the angle diffuses only
``\sqrt{N\,\mathrm{halfwidth}\,\sigma}/r``. Thinning the shell costs acceptance *and* mixing
together: at `halfwidth = 0.02` the same run accepts 8 % and never gets round the ring, so the
angle comes out visibly lumpy — a correct sampler reporting an unconverged chain.

## Continuous and discrete shells

`halfwidth` defaults to zero, giving the exact shell `obs == center`. That is what a **discrete**
spectrum wants — an Ising energy takes finitely many values, and `MicrocanonicalEnsemble(center =
-32)` names one of them exactly.

A **continuous** observable needs a positive `halfwidth`, since exact float equality is never
satisfied and a zero-width shell forbids every state. The width is a modelling choice: too wide
and the shell stops being one energy, too narrow and the acceptance rate collapses because almost
every proposal leaves it.

## See also

- [`BoltzmannEnsemble`](@ref) — the fixed-temperature counterpart.
- [Wang–Landau](wang_landau.md) and [Multicanonical](multicanonical.md) — flat across *many*
  shells at once, which is how the density of states is obtained rather than one shell of it.
