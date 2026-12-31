# Log acceptance ratio for swapping two complete log-weights:
# `[w_i(x_j) - w_i(x_i)] + [w_j(x_i) - w_j(x_j)]`. Complete, not per term -- a composite target's
# ratio covers every term of both resulting log-weights, even when a swap moves only some.
@inline function exchange_log_ratio(lw_i, lw_j, x_i, x_j)
    return (logweight(lw_i, x_j) - logweight(lw_i, x_i)) +
           (logweight(lw_j, x_i) - logweight(lw_j, x_j))
end

@inline _accept_exchange(log_ratio::Real, u::Real) =
    (isnan(log_ratio) && _throw_nan_logratio(); (log_ratio > 0) || (u < exp(log_ratio)))

# position[schedule_index] = member holding it. Built once per exchange in O(n), so pair lookups are
# O(1) rather than a findfirst scan.
function _positions(indices::Vector{Int})
    position = Vector{Int}(undef, length(indices))
    @inbounds for m in eachindex(indices)
        position[indices[m]] = m
    end
    return position
end

# Schedule positions that open a pair this stage.
@inline _pair_ids(pop::Population) = (iseven(pop.stage) ? 1 : 2):2:(size(pop) - 1)

@inline function _check_move(move::Symbol)
    move === :logweight || move === :systems || throw(ArgumentError(
        "move must be :logweight (swap the weights, default) or :systems (swap the " *
        "systems); got :$(move)"))
    return move
end

"""
    exchange!(pop, coordinate; move = :logweight)

Attempt one round of swaps between adjacent schedule positions. `coordinate(system)` is the
observable the ratio is computed from -- `energy` for parallel tempering. The call is identical
under Threads and MPI and with any number of members per rank; under MPI every rank must
make it.

One round offers the disjoint pairs of one parity -- `(1,2), (3,4), ...` alternating with
`(2,3), (4,5), ...` -- so two rounds give every member both of its neighbours.

`move` selects what travels on an accepted swap:

- `:logweight` leaves the systems in place and permutes [`indices`](@ref), so a member's samples
  belong to whichever position it then holds. Cheap when a log-weight is a single slope.
- `:systems` moves the system instead; each member keeps its log-weight and `indices` stays the
  identity. Right when the log-weights are the big objects, as for adaptive windows.

Either way the ratio evaluates the complete log-weights, every term of a composite target
included. Per-pair tallies: [`exchange_statistics`](@ref).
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
# schedule position, which keeps concurrent pairs between the same two ranks apart.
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
        # The pair spans schedule positions k and k+1, so each side takes the other's.
        pop.indices[mine] = pop.indices[mine] == k ? k + 1 : k
    else
        pop.systems[kl] = _trade(pop.backend.comm, pop.systems[kl], partner, 3k + 1,
                                rank(pop) < partner)
    end
    return true
end

function exchange!(pop::Population{<:MPIBackend}, coordinate; move::Symbol = :logweight)
    _check_move(move)
    me = rank(pop)
    position = _positions(pop.indices)

    for k in _pair_ids(pop)
        mi, mj = position[k], position[k + 1]
        oi, oj = _rank_of(pop, mi), _rank_of(pop, mj)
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

# Each rank knows only its own members' new schedule positions; blocks are contiguous and in rank
# order, so gathering them end to end reproduces the global permutation.
function _publish_indices!(pop::Population{<:MPIBackend})
    counts = diff(pop.member_bounds)
    gathered = Vector{Int}(undef, size(pop))
    MPI.Allgatherv!(pop.indices[members(pop)], MPI.VBuffer(gathered, counts), pop.backend.comm)
    pop.indices = gathered
    return pop.indices
end

"""
    exchange_statistics(pop; pooled = false) -> (; attempts, accepted, acceptance)

Three vectors of length `size(pop) - 1`, indexed by the lower position of each adjacent pair:
swaps attempted, swaps accepted, and their ratio. Per pair rather than pooled over the schedule,
because one stuck pair is the diagnostic that matters. Cleared by [`reset!`](@ref).

By default nothing communicates: under MPI each pair is counted by the rank that owns it, so
this is that rank's view -- safe inside an `is_root` branch. `pooled = true` adds the ranks'
counts first and forms `acceptance` from the pooled totals, the only correct order since rates do
not average; **collective, every rank must call it**.

The vectors are copies either way, so the population's own counters stay intact.
"""
function exchange_statistics(pop::Population; pooled::Bool = false)
    attempts, accepted = copy(pop.steps), copy(pop.accepted)
    if pooled
        _allreduce_ranks!(pop, attempts, +)
        _allreduce_ranks!(pop, accepted, +)
    end
    acceptance = [s > 0 ? a / s : 0.0 for (s, a) in zip(attempts, accepted)]
    return (attempts=attempts, accepted=accepted, acceptance=acceptance)
end

"""
    optimize_exchange_interval!(pop, trace, sweeps_after_exchange; base_sweeps, kwargs...)

Retune how many local sweeps each schedule position runs between exchanges, from the integrated
autocorrelation time of its own trace: `base_sweeps * tau_i / median(tau)`, clamped to
`[min_sweeps, max_sweeps]`. A position whose tau is not finite keeps `base_sweeps`.

`trace` is this rank's `(labels, values)` pair, labelled by schedule position, as
[`sort_samples`](@ref) takes it. `sweeps_after_exchange` holds one entry per position and is
updated in place; the return value is that schedule read at the current position of each locally
owned member. `min_points` and `max_lag` go to [`autocorrelation_time`](@ref).

Under MPI this is **collective**: the pairs are gathered, retuned on the root, and the schedule
broadcast back.

Bittner, Nussbaumer & Janke, Phys. Rev. Lett. **101**, 130603 (2008).

!!! warning "Experimental"
    Unit-tested nowhere: its only caller is `examples/mcmc/pt_Ising2D_fullpower_mpi.jl`, which
    the regression gate skips along with every other `*_mpi.jl`. The scaling rule and the
    keywords may still change.
"""
function optimize_exchange_interval!(pop::Population,
                                     trace::Tuple{AbstractVector,AbstractVector},
                                     sweeps_after_exchange::AbstractVector{<:Integer};
                                     base_sweeps::Integer,
                                     min_sweeps::Integer=1,
                                     max_sweeps::Integer=typemax(Int),
                                     min_points::Integer=400,
                                     max_lag::Union{Nothing,Integer}=200)
    n = size(pop)
    length(sweeps_after_exchange) == n || throw(ArgumentError(
        "sweeps_after_exchange must have length size(pop)"))

    if pop isa Population{<:MPIBackend}
        comm = pop.backend.comm
        root = pop.backend.root
        chunks = MPI.gather([trace], comm; root=root)

        if is_root(pop)
            taus = autocorrelation_time(sort_samples(reduce(vcat, chunks), n);
                           min_points=min_points, max_lag=max_lag)
            _retune_exchange_sweeps!(sweeps_after_exchange, taus, base_sweeps,
                                     min_sweeps, max_sweeps)
        end

        MPI.Bcast!(sweeps_after_exchange, root, comm)
        return _local_intervals(pop, sweeps_after_exchange)
    end

    taus = autocorrelation_time(sort_samples([trace], n); min_points=min_points, max_lag=max_lag)
    _retune_exchange_sweeps!(sweeps_after_exchange, taus, base_sweeps, min_sweeps, max_sweeps)
    return _local_intervals(pop, sweeps_after_exchange)
end

# The tuned interval of each locally owned member, read at its current schedule position.
_local_intervals(pop::Population, sweeps_after_exchange) =
    [sweeps_after_exchange[indices(pop)[i]] for i in members(pop)]

function _retune_exchange_sweeps!(sweeps_after_exchange::AbstractVector{<:Integer},
                                  taus::AbstractVector{<:Real},
                                  base_sweeps::Integer,
                                  min_sweeps::Integer,
                                  max_sweeps::Integer)
    finite_taus = filter(isfinite, taus)
    tau_ref = isempty(finite_taus) ? 1.0 : median(finite_taus)

    @inbounds for i in eachindex(sweeps_after_exchange)
        scale = isfinite(taus[i]) ? taus[i] / tau_ref : 1.0
        target = round(Int, base_sweeps * scale)
        sweeps_after_exchange[i] = clamp(target, min_sweeps, max_sweeps)
    end
    return sweeps_after_exchange
end
