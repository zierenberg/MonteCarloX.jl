#### Replica exchange ####
#
# Neighbouring LADDER POSITIONS attempt a swap. What physically moves is a choice:
#
#   move = :logweight  (default)  the cheap one for parallel tempering, where a log-weight is
#                                  a single slope. The configuration stays put, so the member
#                                  that holds a given ladder position changes -- `indices(pop)`.
#   move = :systems                the system travels instead and each member keeps its
#                                  own log-weight for good, so `indices(pop)` stays the
#                                  identity and measurements belong to the member. Right when
#                                  the log-weights are the big objects (adaptive windows).
#
# Pairs alternate between even and odd stages so every member exchanges with both neighbours.
# Within one stage the pairs are DISJOINT -- (1,2),(3,4),... or (2,3),(4,5),... -- so no member
# takes part in two swaps, and the member/position map is stable for the whole sweep.

"""
    exchange_log_ratio(lw_i, lw_j, x_i, x_j)

Log acceptance ratio for exchanging the complete log-weights between two members. Evaluating
complete targets is essential: a partial term exchange may move only selected terms, but its
acceptance ratio still includes every term of each resulting log-weight.
"""
@inline function exchange_log_ratio(lw_i, lw_j, x_i, x_j)
    return (logweight(lw_i, x_j) - logweight(lw_i, x_i)) +
           (logweight(lw_j, x_i) - logweight(lw_j, x_j))
end

@inline _accept_exchange(log_ratio::Real, u::Real) = (log_ratio > 0) || (u < exp(log_ratio))

# position[ladder_index] = member holding it. Built once per sweep in O(n), so pair lookups are
# O(1) rather than a findfirst scan.
function _positions(indices::Vector{Int})
    position = Vector{Int}(undef, length(indices))
    @inbounds for m in eachindex(indices)
        position[indices[m]] = m
    end
    return position
end

# Ladder positions that open a pair this stage.
@inline _pair_ids(pop::Population) = (iseven(pop.stage) ? 1 : 2):2:(size(pop) - 1)

@inline function _check_move(move::Symbol)
    move === :logweight || move === :systems || throw(ArgumentError(
        "move must be :logweight (swap the weights, default) or :systems (swap the " *
        "systems); got :$(move)"))
    return move
end

"""
    exchange!(pop, coordinate; move = :logweight)

Attempt one sweep of neighbour exchanges. `coordinate(system)` is the observable the swap ratio
is computed from -- `energy` for parallel tempering. The population gathers it per member, so
the call is the same under Threads and MPI, and with any number of members per worker.

`move` selects what travels on an accepted swap: `:logweight` leaves the systems in place and
permutes [`indices`](@ref), `:systems` moves the systems and leaves each member
on its own rung. In either case the acceptance ratio evaluates the complete log-weights,
including every term of a composite target. Per-pair tallies are reachable through
[`exchange_statistics`](@ref).
"""
function exchange!(pop::Population{ThreadsBackend}, coordinate; move::Symbol = :logweight)
    _check_move(move)
    position = _positions(pop.indices)
    xs = [coordinate(sys) for sys in pop.systems]

    @inbounds for k in _pair_ids(pop)
        mi, mj = position[k], position[k + 1]
        u = rand(pop.samplers[_local(pop, mi)].rng)
        x_i, x_j = xs[_local(pop, mi)], xs[_local(pop, mj)]
        _swap_local!(pop, mi, mj, k, x_i, x_j, u, move)
    end

    pop.stage = 1 - pop.stage
    return nothing
end

# Both members in this process: decide and apply without any communication.
function _swap_local!(pop::Population, mi::Int, mj::Int, k::Int, x_i, x_j, u::Real,
                      move::Symbol)
    ki, kj = _local(pop, mi), _local(pop, mj)
    sampler_i, sampler_j = pop.samplers[ki], pop.samplers[kj]
    pop.steps[k] += 1
    isfinite(u) || throw(ArgumentError("shared random number `u` must be finite"))
    log_ratio = exchange_log_ratio(sampler_i.logweight, sampler_j.logweight, x_i, x_j)
    accepted = _accept_exchange(log_ratio, u)
    accepted && (pop.accepted[k] += 1)
    accepted || return false
    if move === :logweight
        sampler_i.logweight, sampler_j.logweight = sampler_j.logweight, sampler_i.logweight
        pop.indices[mi], pop.indices[mj] = pop.indices[mj], pop.indices[mi]
    else
        pop.systems[ki], pop.systems[kj] = pop.systems[kj], pop.systems[ki]
    end
    return true
end

# A blocking swap ordered by rank, so the two sides never both sit in `send`. The tag is the
# ladder position, which keeps concurrent pairs between the same two ranks apart.
function _trade(comm, packet, partner::Int, tag::Integer, send_first::Bool)
    if send_first
        MPI.send(packet, comm; dest=partner, tag=tag)
        return MPI.recv(comm; source=partner, tag=tag)
    end
    received = MPI.recv(comm; source=partner, tag=tag)
    MPI.send(packet, comm; dest=partner, tag=tag)
    return received
end

# One member here, its partner on `partner`. `pair_owner` names the side that owns this pair's
# counters and draws the shared random number.
function _swap_remote!(pop::Population{<:MPIBackend}, mine::Int, partner::Int, k::Int,
                       coordinate, pair_owner::Bool, move::Symbol)
    kl = _local(pop, mine)
    sampler = pop.samplers[kl]
    x = coordinate(pop.systems[kl])
    u_mine = pair_owner ? float(rand(sampler.rng)) : NaN

    theirs = _trade(pop.backend.comm, (x=x, u=u_mine), partner, 3k - 2,
                    rank(pop) < partner)

    u = pair_owner ? u_mine : theirs.u
    isfinite(u) || throw(ArgumentError(
        "replica exchange received a non-finite shared random number `u`; check the pair logic"))

    delta = logweight(sampler.logweight, theirs.x) - logweight(sampler.logweight, x)
    other_delta = _trade(pop.backend.comm, delta, partner, 3k, rank(pop) < partner)
    accepted = _accept_exchange(delta + other_delta, u)

    if pair_owner
        pop.steps[k] += 1
        accepted && (pop.accepted[k] += 1)
    end
    accepted || return false

    if move === :logweight
        sampler.logweight = _trade(pop.backend.comm, sampler.logweight, partner, 3k + 1,
                                   rank(pop) < partner)
        # The pair spans ladder positions k and k+1, so each side takes the other's.
        pop.indices[mine] = pop.indices[mine] == k ? k + 1 : k
    else
        pop.systems[kl] = _trade(pop.backend.comm, pop.systems[kl], partner, 3k + 1,
                                rank(pop) < partner)
    end
    return true
end

function exchange!(pop::Population{<:MPIBackend}, coordinate; move::Symbol = :logweight)
    _check_move(move)
    comm = pop.backend.comm
    me = rank(pop)
    position = _positions(pop.indices)

    for k in _pair_ids(pop)
        mi, mj = position[k], position[k + 1]
        oi, oj = _owner(pop, mi), _owner(pop, mj)
        if oi == me && oj == me
            x_i = coordinate(pop.systems[_local(pop, mi)])
            x_j = coordinate(pop.systems[_local(pop, mj)])
            u = rand(pop.samplers[_local(pop, mi)].rng)
            _swap_local!(pop, mi, mj, k, x_i, x_j, u, move)
        elseif oi == me
            _swap_remote!(pop, mi, oj, k, coordinate, true, move)
        elseif oj == me
            _swap_remote!(pop, mj, oi, k, coordinate, false, move)
        end
    end

    move === :logweight && _publish_indices!(pop)
    pop.stage = 1 - pop.stage
    return nothing
end

# Each rank knows only its own members' new ladder positions; blocks are contiguous and in rank
# order, so gathering them end to end reproduces the global permutation.
function _publish_indices!(pop::Population{<:MPIBackend})
    n, p = size(pop), size(pop.backend)
    counts = [length(_block(n, p, r)) for r in 0:(p - 1)]
    gathered = Vector{Int}(undef, n)
    MPI.Allgatherv!(pop.indices[members(pop)], MPI.VBuffer(gathered, counts), pop.backend.comm)
    pop.indices = gathered
    return pop.indices
end

"""
    exchange_statistics(pop) -> (; attempts, accepted, acceptance)

Per adjacent ladder pair: how many swaps were attempted, how many accepted, and the ratio. Kept
per pair rather than pooled, because a single stuck pair is the diagnostic that matters and
pooling hides it. Named apart from a sampler's own [`acceptance_rate`](@ref), which measures
its moves, not the ladder.

Nothing here communicates: under MPI each pair is counted by the one worker that owns it, so
this is that worker's view, and the global one is an explicit [`reduce_to_root!`](@ref) of
`attempts` and `accepted` (reduce those, then divide -- rates do not average). That keeps the
accessor safe to call inside an `is_root` branch, which a collective one is not.

The arrays are copies, so reducing them in place leaves the population's own counters intact.
"""
function exchange_statistics(pop::Population)
    attempts, accepted = copy(pop.steps), copy(pop.accepted)
    acceptance = [s > 0 ? a / s : 0.0 for (s, a) in zip(attempts, accepted)]
    return (attempts=attempts, accepted=accepted, acceptance=acceptance)
end
