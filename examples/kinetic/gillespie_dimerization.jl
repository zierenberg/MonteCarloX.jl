# # Reversible Dimerization with Gillespie Algorithm
#
# This example demonstrates continuous-time stochastic simulation of a
# reversible dimerization reaction using the Gillespie algorithm [KineticSampler 1976, 1977]:
#
# ```math
# A + B \underset{k_\text{off}}{\stackrel{k_\text{on}}{\rightleftharpoons}} AB
# ```
#
# The Gillespie algorithm samples exact trajectories of the chemical master
# equation by drawing the time to the next reaction event from an exponential
# distribution and selecting the reaction channel proportionally to its rate.
#
# We implement the same simulation twice: first **handwritten**, with the
# propensities and the state update written out for this one model, and then as
# a **general reaction network** driven by a stoichiometry matrix, which keeps
# the propensities in a persistent ledger behind the same loop.

using Random, StatsBase, Plots
using MonteCarloX

# ## System definition
#
# The system holds only the molecule counts and rate constants — pure state, no
# rate bookkeeping. Both versions share it: `fire_channel!` fires a reaction channel
# (association A + B → AB, dissociation AB → A + B).

mutable struct ReversibleDimerModel
    A    :: Int
    B    :: Int
    AB   :: Int
    k_on  :: Float64
    k_off :: Float64
end

function fire_channel!(sys::ReversibleDimerModel, event::Int, t)
    if event == 1 && sys.A > 0 && sys.B > 0
        sys.A -= 1;  sys.B -= 1;  sys.AB += 1
    elseif event == 2 && sys.AB > 0
        sys.A += 1;  sys.B += 1;  sys.AB -= 1
    end
    return sys
end
nothing #hide

# ## Parameters
#
# We start with 30 molecules of A, 20 of B, and no dimers. The on-rate
# ``k_\text{on} = 0.01`` and off-rate ``k_\text{off} = 0.5`` set the
# equilibrium dimer fraction. Both runs record the counts every 0.5 time units.

T = 200.0
measurement_times = collect(0.0:0.5:T)
make_measurements() = Measurements((A = (s -> s.A) => Int[], B = (s -> s.B) => Int[], AB = (s -> s.AB) => Int[]), measurement_times)

# ## Version 1: handwritten rate function
#
# The propensities are a plain function of the state, rebuilt from scratch at
# every step. The sampler stores that function as its `source`, so `step!` is
# handed the *system* and asks for the rates itself — once per step, which is
# what lets them follow the state. Nothing is maintained between events, at the
# cost of evaluating and allocating the full propensity vector for every one.
# Measurements are recorded **before** the channel fires, so each
# sample reflects the state during the inter-event interval.

## propensities: rates at which each reaction fires
reaction_rates(sys::ReversibleDimerModel) = [
    sys.k_on  * sys.A * sys.B,   ## association
    sys.k_off * sys.AB,          ## dissociation
]

sys1  = ReversibleDimerModel(30, 20, 0, 0.01, 0.5)
kmc1  = KineticSampler(Xoshiro(23), reaction_rates)
meas1 = make_measurements()

measure!(meas1, sys1, time(kmc1))        ## record initial state
while time(kmc1) <= T
    t_new, event = step!(kmc1, sys1)
    measure!(meas1, sys1, t_new)        ## before the channel fires
    fire_channel!(sys1, event, t_new)   ## fire the channel
end

println("Handwritten : A=$(sys1.A), B=$(sys1.B), AB=$(sys1.AB) after $(kmc1.steps) events")

# ## Version 2: a general reaction network
#
# Writing the propensities and the state update by hand stops scaling once a
# network has more than a couple of channels. The general form is the
# **stoichiometry matrix** ``S``, one column per reaction, giving how each
# reaction changes each species — from which both mass action and the state
# update follow, so neither is written per model:
#
# ```math
# a_r(n) = k_r \prod_i \binom{n_i}{\nu^-_{ir}}, \qquad n \mathrel{+}= S_{:,r}
# ```
#
# That is about twenty lines over an `EventRateTree`, which keeps the
# propensities in a persistent ledger (`O(\log R)` per update and per draw)
# instead of rebuilding the vector every event. MonteCarloX deliberately ships
# no such type: it would have to hold the system, and a core event source holds
# numbers only. Written here, it stays yours to shape.

struct ReactionNetwork{T}
    counts::Vector{Int}       ## species populations
    reactants::Matrix{Int}    ## species × reactions, consumed
    stoich::Matrix{Int}       ## species × reactions, net change
    k::Vector{Float64}        ## rate constants
    rates::T                  ## the ledger (an EventRateTree)
end

function ReactionNetwork(counts, reactants, products, k)
    net = ReactionNetwork(collect(counts), reactants, products .- reactants,
                          collect(k), EventRateTree(length(k)))
    return refresh!(net)
end

## mass action: k_r times the number of distinct reactant combinations
propensity(net::ReactionNetwork, r::Int) =
    net.k[r] * prod(binomial(net.counts[i], net.reactants[i, r])
                    for i in eachindex(net.counts))

function refresh!(net::ReactionNetwork)
    for r in eachindex(net.k)
        net.rates[r] = propensity(net, r)
    end
    return net
end

## firing a channel IS its stoichiometry column -- no per-model update to write
function fire!(net::ReactionNetwork, r::Int, t)
    @views net.counts .+= net.stoich[:, r]
    refresh!(net)
    return nothing
end

#  species A, B, AB  ×  reactions  (A + B -> AB, AB -> A + B)
reactants = [1 0;
             1 0;
             0 1]
products  = [0 1;
             0 1;
             1 0]

net   = ReactionNetwork([30, 20, 0], reactants, products, [0.01, 0.5])
kmc2  = KineticSampler(Xoshiro(23), net -> net.rates)
meas2 = Measurements((A = (n -> n.counts[1]) => Int[], B = (n -> n.counts[2]) => Int[],
                      AB = (n -> n.counts[3]) => Int[]), measurement_times)

measure!(meas2, net, time(kmc2))
while time(kmc2) <= T
    t_new, event = step!(kmc2, net)
    measure!(meas2, net, t_new)
    fire!(net, event, t_new)
end

println("Network     : A=$(net.counts[1]), B=$(net.counts[2]), AB=$(net.counts[3]) " *
        "after $(kmc2.steps) events")

# Under the shared seed both loops draw identical waiting times and channels —
# the network performs exactly the bookkeeping written out above, so the two
# trajectories coincide event by event.

# ## Trajectory
#
# The system reaches a dynamic equilibrium in which molecules continuously
# associate and dissociate. The sum A + B + 2·AB is conserved throughout.

A_t  = meas2[:A].data
B_t  = meas2[:B].data
AB_t = meas2[:AB].data

plot(measurement_times, A_t;  lw=2, label="A",
     xlabel="Time", ylabel="Count",
     title="Reversible dimerization trajectory",
     size=(700, 280), margin=5Plots.mm)
plot!(measurement_times, B_t;  lw=2, label="B")
plot!(measurement_times, AB_t; lw=2, label="AB")

# ## Equilibrium statistics
#
# Time-averaged counts after the system has equilibrated. The law of mass
# action predicts ``\langle AB \rangle / (\langle A\rangle\langle B\rangle)
# = k_\text{on}/k_\text{off}``.

t_eq  = T / 4   ## discard first quarter as transient
i_eq  = searchsortedfirst(measurement_times, t_eq)

equilibrium_ratio(meas) =
    mean(meas[:AB].data[i_eq:end]) /
    (mean(meas[:A].data[i_eq:end]) * mean(meas[:B].data[i_eq:end]))

println("Mass-action ratio — handwritten: ", round(equilibrium_ratio(meas1); digits=4),
        "  network: ",                       round(equilibrium_ratio(meas2); digits=4),
        "  exact: ",                         round(sys1.k_on / sys1.k_off;   digits=4))

# ## References
#
# - D. T. Gillespie, *A general method for numerically simulating the stochastic time evolution of
#   coupled chemical reactions*, J. Comput. Phys. **22**, 403 (1976).
#   [doi:10.1016/0021-9991(76)90041-3](https://doi.org/10.1016/0021-9991(76)90041-3)
# - D. T. Gillespie, *Exact stochastic simulation of coupled chemical reactions*,
#   J. Phys. Chem. **81**, 2340 (1977).
#   [doi:10.1021/j100540a008](https://doi.org/10.1021/j100540a008)
