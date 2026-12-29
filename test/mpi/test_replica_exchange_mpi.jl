# Multi-rank replica exchange (parallel tempering) over an MPIBackend.
#
# Run with 2 ranks:  mpiexec -n 2 julia --project test/mpi/test_replica_exchange_mpi.jl
# Launched from test/runtests.jl when MCX_TEST_MPI=true.
#
# The single-process suite can only build a 1-rank MPIBackend, so the actual cross-rank path
# (_swap_remote!, _trade, _rank_of, Allgatherv) is never hit there. This file exercises it with
# >=2 ranks and exits non-zero on any failed assertion.

using MPI
using StatsBase: coef
using MonteCarloX
using Random

MPI.Init()
comm = MPI.COMM_WORLD
rank = MPI.Comm_rank(comm)
nranks = MPI.Comm_size(comm)
nranks >= 2 || error("this test needs at least 2 MPI ranks (got $nranks)")

pass = true
chk(cond, msg) = (cond || (println("rank $rank FAIL: $msg"); global pass = false); cond)

# One replica per rank on a β-schedule: rank 0 is cold (β=1.0), rank 1 hot (β=0.5).
betas = [1.0, 0.5]
backend = init(:MPI)
mine = distribute(nranks, backend)
smps = [MetropolisSampler(MersenneTwister(100 + i - 1), BoltzmannEnsemble(β = betas[i]))
        for i in mine]
syss = [Ref(0.0) for _ in mine]
pt   = Population(backend, smps, syss)
sampler  = first(samplers(pt))
me   = first(members(pt))

chk(pt isa MonteCarloX.Population{<:MonteCarloX.MPIBackend}, "MPI Population type")
chk(size(pt) == nranks, "size(pt) == nranks")
chk(members(pt) == (rank + 1):(rank + 1), "this rank owns exactly its own member")
chk(indices(pt)[me] == rank + 1, "the schedule starts as the identity")

# ---- forced ACCEPT: (β_i−β_j)(x_i−x_j) > 0 makes log_ratio > 0, accepted regardless of u ----
# rank 0 (β=1.0) carries the higher energy, rank 1 (β=0.5) the lower → guaranteed swap.
first(systems(pt))[] = rank == 0 ? 0.0 : -5.0
exchange!(pt, r -> r[])

# After the swap the two ranks trade log-weights (β) and the permutation becomes [2, 1].
if rank == 0
    chk(coef(logweight(sampler)) == -0.5, "rank 0 β swapped to 0.5")
else
    chk(coef(logweight(sampler)) == -1.0, "rank 1 β swapped to 1.0")
end
chk(sort(indices(pt)) == collect(1:nranks), "schedule indices are a permutation")
chk(indices(pt) == [2, 1],                  "schedule permuted to [2,1] after the swap")
chk(pt.stage == 1, "stage flipped to 1")

# ---- per-pair tallies are LOCAL: the pair's owning rank counted it, nobody else ----
# Nothing here communicates, so calling it inside an is_root branch cannot deadlock.
stats    = exchange_statistics(pt)
attempts, accepted, rates = stats.attempts, stats.accepted, stats.acceptance
chk(length(attempts) == nranks - 1, "one tally per adjacent pair")
chk(all(0.0 .<= rates .<= 1.0),     "acceptance in [0,1]")
if rank == 0
    chk(attempts[1] == 1, "the owning rank counted one attempt")
    chk(accepted[1] == 1, "the owning rank counted one acceptance")
    chk(rates[1] == 1.0,  "forced swap gives acceptance 1.0 on the owner")
else
    chk(all(iszero, attempts), "a non-owning rank counts nothing")
end

# ---- the global view is an explicit collective, called by every rank ----
pooled = exchange_statistics(pt; pooled = true)
chk(pooled.attempts[1] == 1, "pooled attempts over all ranks")
chk(pooled.accepted[1] == 1, "pooled acceptances over all ranks")
chk(pooled.acceptance[1] == 1.0, "acceptance formed from the pooled counts, on every rank")
chk(exchange_statistics(pt).attempts == attempts, "pooling leaves the population counters intact")

# ---- run several more sweeps; the schedule must stay a valid permutation every step ----
for s in 1:6
    first(systems(pt))[] = rank == 0 ? 0.0 : randn(sampler.rng)
    exchange!(pt, r -> r[])
    chk(sort(indices(pt)) == collect(1:nranks), "indices stay a permutation (sweep $s)")
end

# ---- a schedule-position measurement: record the index, gather, group ----
traces = [Tuple{Int,Float64}[] for _ in 1:size(pt)]
for _ in 1:4
    with_parallel(pt) do i, sys, a
        push!(traces[i], (indices(pt)[i], sys[]))
    end
    exchange!(pt, r -> r[])
end
collected = gather_to_root(pt, traces)
if MonteCarloX.is_root(pt)
    sorted = sort_samples([(first.(t), last.(t)) for t in collected], size(pt))
    chk(length(sorted) == nranks, "one trace per schedule position")
    chk(sum(length, sorted) == 4 * nranks, "every sample from every rank arrived")
else
    chk(isempty(collected), "gather_to_root leaves non-root empty")
end

# ---- reset! returns to the identity permutation / zero stats ----
reset!(pt)
chk(pt.stage == 0, "stage reset to 0")
chk(indices(pt) == collect(1:nranks), "indices reset to identity")
final = exchange_statistics(pt)
chk(all(iszero, final.attempts) && all(iszero, final.accepted), "counters reset")

# ---- with_parallel(; combine) reduces across ranks, not just locally ----
# rank 0 holds a true, rank 1 a false: a local-only fold would disagree between the ranks.
chk(with_parallel((i, sys, a) -> true, pt; combine = &), "all-true reduces to true")
chk(!with_parallel((i, sys, a) -> rank == 0, pt; combine = &), "one false rank makes it false")
chk(with_parallel((i, sys, a) -> 1, pt; combine = +) == nranks, "sum counts every rank's members")

# ---- SEVERAL members per rank: the point of decoupling members from workers ----
# With 2n members over n ranks each rank owns two. Stage 0 pairs (1,2) and (3,4), which for
# n=2 are both rank-local and need no communication; stage 1 pairs (2,3), which spans ranks.
# Alternating stages therefore exercises the local and the remote branch in one test.
nmem = 2 * nranks
betas2 = collect(range(1.0, 0.4; length=nmem))
mine2 = distribute(nmem, backend)
smps2 = [MetropolisSampler(MersenneTwister(500 + i), BoltzmannEnsemble(β = betas2[i]))
         for i in mine2]
syss2 = [Ref(float(-i)) for i in mine2]
pt2 = Population(backend, smps2, syss2)

chk(size(pt2) == nmem, "size(pt2) counts members, not ranks")
chk(length(members(pt2)) == 2, "each rank owns two members")
chk(length(samplers(pt2)) == 2, "two local samplers")

for s in 1:8
    with_parallel(pt2) do i, sys, a
        sys[] = -float(i) + 0.1 * randn(a.rng)
    end
    exchange!(pt2, r -> r[])
    chk(sort(indices(pt2)) == collect(1:nmem),
        "multi-member schedule stays a permutation (sweep $s)")
end

# Both branches ran: the local pairs (odd k) and the cross-rank pair (even k) were all attempted.
all_attempts = exchange_statistics(pt2; pooled = true).attempts
chk(all(>(0), all_attempts), "every adjacent pair was attempted, local and remote alike")

# No log-weight was created or lost, only moved between members. Collecting the slopes is a
# gather, not a reduction.
coefs = fill(NaN, size(pt2))
for (k, i) in enumerate(members(pt2))
    coefs[i] = coef(logweight(samplers(pt2)[k]))
end
allcoefs = gather_to_root(pt2, coefs)
if MonteCarloX.is_root(pt2)
    chk(sort(allcoefs) ≈ sort(-betas2), "the full set of log-weights survived the exchanges")
end

# ---- moving systems keeps weights in place, including across ranks ----
smps3 = [MetropolisSampler(MersenneTwister(700 + i), BoltzmannEnsemble(β = betas2[i]))
         for i in mine2]
pt3 = Population(backend, smps3, [Ref(-float(i)) for i in mine2])
for _ in 1:4
    exchange!(pt3, r -> r[]; move=:systems)
end
chk(indices(pt3) == collect(1:nmem), "system moves leave the schedule permutation alone")
local_coefs = [coef(logweight(a)) for a in samplers(pt3)]
chk(all(local_coefs[k] ≈ -betas2[members(pt3)[k]] for k in eachindex(local_coefs)),
    "system moves leave log-weights with their members")
local_systems = fill(NaN, nmem)
for (k, i) in enumerate(members(pt3))
    local_systems[i] = systems(pt3)[k][]
end
all_systems = gather_to_root(pt3, local_systems)
if MonteCarloX.is_root(pt3)
    chk(sort(all_systems) ≈ sort(-float.(1:nmem)),
        "remote system moves preserve the system multiset")
end

# ---- per-member state: global length, global index ----
# `with_parallel` hands `f` the GLOBAL member index, which is what `indices` uses and what
# `gather_to_root` requires. Sizing per-member state by the local count instead is the trap the
# docstring names: it works on rank 0, where global and local coincide, and throws everywhere else.
smps4 = [MetropolisSampler(MersenneTwister(900 + i), BoltzmannEnsemble(β = 1.0)) for i in mine2]
pt4 = Population(backend, smps4)

global_state = zeros(nmem)                       # size(pop) entries -- the convention
with_parallel(pt4) do i, _sampler
    global_state[i] += 1.0
end
chk(all(global_state[i] == 1.0 for i in members(pt4)),
    "global-length per-member state is written at every owned member")
chk(all(global_state[i] == 0.0 for i in 1:nmem if !(i in members(pt4))),
    "a rank touches only its own members")
chk(gather_to_root(pt4, global_state) |> (g -> !MonteCarloX.is_root(pt4) || all(isone, g)),
    "gather_to_root accepts the global-length array and sees every member written")

local_state = zeros(length(members(pt4)))        # the trap
threw = try
    with_parallel(pt4) do i, _sampler
        local_state[i] += 1.0
    end
    false
catch err
    err isa BoundsError
end
chk(rank == 0 ? !threw : threw,
    "local-length per-member state indexed globally: fine on rank 0, BoundsError beyond it")

chk((try; gather_to_root(pt4, local_state); false; catch e; e isa ArgumentError; end),
    "gather_to_root rejects a local-length per-member array")

# ---- global pass/fail: every rank must pass ----
all_pass = MPI.Allreduce(pass ? 1 : 0, MPI.PROD, comm) == 1
if MonteCarloX.is_root(pt)
    println(all_pass ? "MPI replica-exchange: ALL PASS ($nranks ranks)" :
                       "MPI replica-exchange: FAILURES")
end
MPI.Finalize()
exit(all_pass ? 0 : 1)
