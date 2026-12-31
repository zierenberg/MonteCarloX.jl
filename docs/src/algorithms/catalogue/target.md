# A shared sampling problem

The catalogue uses one one-dimensional target with two equivalent interpretations.

## Inference

Start with a standard Gaussian prior and observe that ``x^2`` is near one:

```math
x \sim \mathcal{N}(0, 1), \qquad
y \mid x \sim \mathcal{N}(x^2, 1), \qquad y = 1.
```

Both negative and positive values of ``x`` are plausible. Introduce a likelihood-strength
parameter ``r \geq 0``:

```math
w_r(x) = p(x)\,p(y \mid x)^r
       \propto \exp\!\left[-\frac{x^2}{2}
                    - r\frac{(x^2-1)^2}{2}\right].
```

``r=1`` gives the posterior. We introduce ``r`` as a tuning parameter to create
intermediate targets for replica exchange; ``r=0`` gives the prior alone.

## A particle in a potential

The same target describes a particle at position ``x`` in the potential

```math
U_r(x) = \frac{x^2}{2} + r\frac{(x^2-1)^2}{2}.
```

In units where ``k_\mathrm{B}T=1``, its equilibrium density is proportional to
``e^{-U_r(x)}``, exactly the same shape as ``w_r(x)``. At ``r=0`` the potential
is a single quadratic well. The minimum at zero bifurcates into two wells at
``r_c = 1/2``; for ``r>r_c`` a barrier separates them.

## One log-weight

Both perspectives give the same log-weight, up to an additive constant:
``\log w_r(x) = -U_r(x) + \text{constant}``. The parameter ``r`` controls the
likelihood strength or, equivalently, the potential shape.

```@example target
using Distributions, Plots

prior = Normal(0, 1)
logprior(x) = logpdf(prior, x)
loglikelihood(x) = -(x^2 - 1)^2 / 2
logtarget(x, r) = logprior(x) + r * loglikelihood(x)

grid = range(-2.5, 2.5; length = 1001)
potential(x, r) = -logtarget(x, r)
function normalized_curve(r)
    values = exp.(logtarget.(grid, r))
    values ./= sum(values) * step(grid)
end
p1 = plot(; xlabel = "x", ylabel = "potential (shifted)", ylims = (0, 3))
p2 = plot(; xlabel = "x", ylabel = "density")
for r in (0.0, 0.25, 0.5, 1.0)
    U = potential.(grid, r)
    plot!(p1, grid, U .- minimum(U); label = "r = $r")
    plot!(p2, grid, normalized_curve(r); label = "r = $r")
end
plot(p1, p2; layout = (1, 2), size = (900, 350))
```