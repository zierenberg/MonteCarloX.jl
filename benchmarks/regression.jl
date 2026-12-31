#!/usr/bin/env julia
#### MonteCarloX API regression gate ####
#
#     julia benchmarks/regression.jl --record    # capture the reference — run this ONCE, now
#     julia benchmarks/regression.jl             # check against the reference
#     julia benchmarks/regression.jl --quick     # examples only; skip the external-package suite
#     julia benchmarks/regression.jl --strict    # also fail on timing drift, not only correctness
#     julia benchmarks/regression.jl --no-tests  # skip the unit suites (examples/benchmarks only)
#
# One entry point for "did the API change break anything". It drives the two harnesses that
# already exist (examples/benchtimes.jl, benchmarks/benchmark_all.jl) and keeps their PHYSICS
# output as a git-tracked reference under benchmarks/regression/. Timing references are per
# machine and stay local -- see below.
#
# TWO CLASSES OF CHECK, deliberately separated.
#
# CORRECTNESS — decides the exit code. Immune to the machine, the load and who runs it,
# because every example and benchmark is seeded:
#   * all four unit suites pass (MonteCarloX, MCXSpins, MCXSoftMatter, MCXLatticeMatter) --
#     the only coverage of Wang-Landau, Wolff, SiteEvents/NFoldRates (MCXSpins), RejectionSampling and the
#     BalanceFunctions, none of which any gated example exercises
#   * every example runs to completion
#   * every regenerated example cache is byte-identical  (examples/benchtimes.jl --compare)
#   * every MCX physics column of the spin benchmarks is byte-identical
# An API change that preserves the random streams MUST leave all of this untouched. A stage
# that intends to change a stream re-records in the same commit, with the diff reviewed.
#
# The byte-identical cache check is also the ONLY check on the seam between MonteCarloX and the
# model packages: it caught a `CrystalField` accessor change that MCXSpins' own suite could not
# see, because the suite tested the accessor and the example read the field.
#
# TIMING — reported always, fails only under --strict. NOT portable: a shell spawned from an
# IDE/agent runs ~1.4-1.5x slow on pure compute on Apple Silicon (inherited QoS class puts
# the work on efficiency cores), which is larger than every tolerance below. So record and
# check from the SAME kind of shell; the recorded context is printed on a mismatch.
#
# The PHYSICS reference IS the published artifact: docs/src/data/bench_*.tsv and benchmarks.tsv,
# which the benchmark pages read. `--record` rewrites those, so there is exactly one tracked copy
# and the page can never disagree with the gate. (It used to keep a second snapshot under
# benchmarks/regression/, and the two drifted two weeks apart.)
#
# Everything timing is per machine and deliberately NOT tracked: the run logs,
# benchmarks/timings/<machine>.tsv, and the hostname-tagged examples-<machine>.tsv /
# context-<machine>.tsv. A committed timing reference referees nobody else's machine, so each
# user runs `--record` once locally; until they do, the timing comparison SKIPs and correctness
# still decides the exit code.

const REPO    = normpath(joinpath(@__DIR__, ".."))
const REFDIR  = joinpath(@__DIR__, "regression")
const TAG     = first(split(gethostname(), '.'))
const EXDIR   = joinpath(REPO, "examples")
const DATADIR = joinpath(REPO, "docs", "src", "data")

# Only these four examples carry enough compute to show a kernel change; the rest sit on the
# ~3 s package-load floor where the run-to-run spread is +-20%.
const COMPUTE_HEAVY = ["mcmc/glauber_nonreciprocal_Ising2D.jl", "mcmc/muca_LJgas.jl",
                       "mcmc/muca_OU.jl", "mcmc/muca_sum_gaussian.jl"]

const TOL_TOTAL, TOL_HEAVY, TOL_FACTOR = 3.0, 5.0, 7.0   # per cent

# Which columns of each bench_*.tsv are CORRECTNESS (MCX physics + the exact referee).
# The reference packages' own columns legitimately drift — their versions are not pinned to
# ours — and the timing columns are not portable, so neither is compared here.
const PHYSICS_COLS = ["bench_montecarlo"   => [1, 3, 4, 5],   # T, e_mcx, e_exact, de_mcx
                      "bench_carlo"        => [1, 3, 4, 5],
                      "bench_sunny_ising"  => [1, 3, 4, 5],
                      "bench_spinmc"       => [1, 4, 5],   # T, m_mcx, dm_mcx
                      "bench_cceiling"     => [3]]         # c_e_site

context() = get(ENV, "MCX_REGRESSION_CONTEXT", get(ENV, "TERM_PROGRAM", "unknown"))

#### running the two harnesses ####

# benchtimes manages its own scratch data dir and writes benchmarks/timings/<tag>.tsv.
# --compare additionally diffs every regenerated cache against the tracked one.
function run_examples()
    script = joinpath(EXDIR, "benchtimes.jl")
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$EXDIR $script --compare`
    env = copy(ENV); env["GKSwstype"] = "100"
    out = IOBuffer()
    ok = success(pipeline(setenv(cmd, env); stdout = out, stderr = out))
    text = String(take!(out))
    timings = joinpath(REPO, "benchmarks", "timings", TAG * ".tsv")
    return (ok = ok, text = text, timings = timings)
end

# The unit suites are the ONLY systematic coverage of several API-change paths that no
# gated example touches at all: Wang-Landau, Wolff/cluster_update, SiteEvents/NFoldRates,
# RejectionSampling, ConstantEnsemble and every BalanceFunction. Pass/fail only -- no
# reference, no timing, so they are pure correctness and cheap to keep green.
const TEST_PKGS = ["." => "MonteCarloX", "MCXSpins" => "MCXSpins",
                   "MCXSoftMatter" => "MCXSoftMatter", "MCXLatticeMatter" => "MCXLatticeMatter"]

function run_tests()
    results = Tuple{String,Bool}[]
    for (dir, name) in TEST_PKGS
        proj = normpath(joinpath(REPO, dir))
        isfile(joinpath(proj, "Project.toml")) || continue
        cmd = `$(Base.julia_cmd()) --startup-file=no --project=$proj -e "using Pkg; Pkg.test()"`
        env = copy(ENV); env["GKSwstype"] = "100"
        out = IOBuffer()
        ok = success(pipeline(setenv(cmd, env); stdout = out, stderr = out))
        ok || write(joinpath(REFDIR, "last-test-$name.log"), String(take!(out)))
        push!(results, (name, ok))
        println("  ", ok ? "PASS" : "FAIL", "  ", name, ok ? "" : "   log: benchmarks/regression/last-test-$name.log")
    end
    return results
end

function run_benchmarks(scratch)
    script = joinpath(@__DIR__, "benchmark_all.jl")
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(@__DIR__) $script`
    env = copy(ENV); env["GKSwstype"] = "100"; env["MCX_EXAMPLE_DATA"] = scratch
    out = IOBuffer()
    ok = success(pipeline(setenv(cmd, env); stdout = out, stderr = out))
    return (ok = ok, text = String(take!(out)))
end

#### parsing ####

# benchtimes' own TSV: "example<TAB>seconds<TAB>status", after "# "-prefixed metadata.
function read_timings(path)
    rows = Tuple{String,Float64,String}[]
    isfile(path) || return rows
    for l in eachline(path)
        startswith(l, "#") && continue
        p = split(rstrip(l, '\n'), '\t')
        length(p) == 3 && p[1] != "example" || continue
        push!(rows, (p[1], parse(Float64, p[2]), p[3]))
    end
    return rows
end

# The "cache comparison vs docs/src/data: N identical, M differing, K not regenerated" line
# plus the names on the "  DIFFERS  <file>" lines beneath it.
function read_cache_verdict(text)
    differing = String[]
    counts = (identical = -1, differing = -1, absent = -1)
    for l in eachline(IOBuffer(text))
        if (m = match(r"cache comparison vs docs/src/data: (\d+) identical, (\d+) differing, (\d+) not regenerated", l)) !== nothing
            counts = (identical = parse(Int, m[1]), differing = parse(Int, m[2]), absent = parse(Int, m[3]))
        elseif (m = match(r"^\s*DIFFERS\s+(\S+)", l)) !== nothing
            push!(differing, m[1])
        end
    end
    return (counts = counts, differing = differing)
end

read_table(path) = [split(rstrip(l, '\n'), '\t') for l in eachline(path) if !isempty(strip(l))]

pct(a, b) = a == 0 ? (b == 0 ? 0.0 : Inf) : 100 * (b - a) / a

#### record ####

function do_record(quick, notests)
    mkpath(REFDIR)
    println("recording reference on $TAG (julia $VERSION, context '$(context())')")
    println()

    if notests
        println("[1/3] unit suites SKIPPED (--no-tests)")
    else
        println("[1/3] unit suites ...")
        tr = run_tests()
        if any(!ok for (_, ok) in tr)
            println("  REFUSING to record: the test suite is red.")
            return 1
        end
    end

    println("[2/3] examples (benchtimes --compare) ...")
    ex = run_examples()
    rows = read_timings(ex.timings)
    cache = read_cache_verdict(ex.text)
    failed = [r[1] for r in rows if r[3] != "ok"]
    if !isempty(failed) || !isempty(cache.differing)
        println("  REFUSING to record: the baseline itself is not clean.")
        isempty(failed) || println("    failed examples : ", join(failed, ", "))
        isempty(cache.differing) || println("    differing caches: ", join(cache.differing, ", "))
        write(joinpath(REFDIR, "last-record.log"), ex.text)
        return 1
    end
    cp(ex.timings, joinpath(REFDIR, "examples-$TAG.tsv"); force = true)
    println("  ", length(rows), " rows, all ok; ", cache.counts.identical, " caches identical")

    if quick
        println("[3/3] spin benchmarks SKIPPED (--quick)")
    else
        println("[3/3] spin benchmarks (benchmark_all.jl) ...")
        scratch = mktempdir()
        bm = run_benchmarks(scratch)
        if !bm.ok
            println("  REFUSING to record: benchmark_all.jl failed; log in ", REFDIR)
            write(joinpath(REFDIR, "last-record.log"), bm.text)
            return 1
        end
        for f in readdir(scratch)
            endswith(f, ".tsv") && cp(joinpath(scratch, f), joinpath(DATADIR, f); force = true)
        end
        println("  recorded ", count(endswith(".tsv"), readdir(scratch)),
                " files into docs/src/data (the published artifact IS the reference)")
    end

    open(joinpath(REFDIR, "context-$TAG.tsv"), "w") do io
        println(io, "key\tvalue")
        println(io, "host\t",    gethostname())
        println(io, "cpu\t",     Sys.cpu_info()[1].model)
        println(io, "julia\t",   VERSION)
        println(io, "threads\t", Threads.nthreads())
        println(io, "context\t", context())
        println(io, "quick\t",   quick)
        println(io, "notests\t", notests)
        println(io, "date\t",    Libc.strftime("%Y-%m-%dT%H:%M:%S", time()))
    end

    println()
    println("reference written to benchmarks/regression/ — commit it to make it a reference.")
    return 0
end

#### check ####

# Returns (nfail, nwarn); prints one line per gate.
function check_examples()
    nfail = nwarn = 0
    ex = run_examples()
    new = read_timings(ex.timings)
    cache = read_cache_verdict(ex.text)

    failed = [r[1] for r in new if r[3] != "ok"]
    if isempty(failed)
        println("  PASS  all ", length(new), " examples ran")
    else
        println("  FAIL  examples failed: ", join(failed, ", ")); nfail += 1
    end

    if isempty(cache.differing)
        println("  PASS  all ", cache.counts.identical, " regenerated caches byte-identical")
    else
        println("  FAIL  ", length(cache.differing), " caches changed (random streams moved):")
        foreach(f -> println("          ", f), cache.differing); nfail += 1
    end

    # Timings are per-machine and stay local: the reference is gitignored, so a fresh clone has
    # none. Its absence must never touch the exit code -- correctness above already ran.
    refp = joinpath(REFDIR, "examples-$TAG.tsv")
    if !isfile(refp)
        println("  SKIP  no local timing reference for $TAG — `--record` writes one (gitignored)")
    else
        ref = Dict(r[1] => r[2] for r in read_timings(refp))
        tnew = sum(r[2] for r in new; init = 0.0)
        tref = sum(values(ref); init = 0.0)
        d = pct(tref, tnew)
        tag = abs(d) <= TOL_TOTAL ? "PASS" : (nwarn += 1; "WARN")
        println("  $tag  total ", round(tnew; digits = 1), " s vs ", round(tref; digits = 1),
                " s (", sprint(show, round(d; digits = 1)), " %, tol ±$TOL_TOTAL %)")

        for (name, secs, _) in new
            name in COMPUTE_HEAVY && haskey(ref, name) || continue
            dd = pct(ref[name], secs)
            abs(dd) <= TOL_HEAVY && continue
            println("  WARN  ", name, " ", round(dd; digits = 1), " % (tol ±$TOL_HEAVY %)")
            nwarn += 1
        end
    end
    write(joinpath(REFDIR, "last-check.log"), ex.text)
    return nfail, nwarn
end

function check_benchmarks()
    nfail = nwarn = 0
    isfile(joinpath(DATADIR, "benchmarks.tsv")) ||
        (println("  SKIP  no benchmark reference in docs/src/data"); return 0, 0)

    scratch = mktempdir()
    bm = run_benchmarks(scratch)
    if !bm.ok
        println("  FAIL  benchmark_all.jl errored; log in benchmarks/regression/last-check-bench.log")
        write(joinpath(REFDIR, "last-check-bench.log"), bm.text)
        return 1, 0
    end

    for (stem, keep) in PHYSICS_COLS
        rp, np = joinpath(DATADIR, stem * ".tsv"), joinpath(scratch, stem * ".tsv")
        if !isfile(rp) || !isfile(np)
            println("  SKIP  $stem (missing)"); continue
        end
        a, b = read_table(rp), read_table(np)
        if length(a) != length(b)
            println("  FAIL  $stem row count ", length(a), " -> ", length(b)); nfail += 1; continue
        end
        # A column added or removed is a schema change, not a physics change: say so rather than
        # indexing past the end of the older table.
        ncol = minimum(length, a), minimum(length, b)
        if any(j -> j > minimum(ncol), keep)
            println("  FAIL  $stem column count ", ncol[1], " -> ", ncol[2],
                    " (physics cols ", join(keep, ","), " need re-recording)"); nfail += 1; continue
        end
        bad = [(i, j) for i in 2:length(a) for j in keep if a[i][j] != b[i][j]]
        if isempty(bad)
            println("  PASS  $stem physics byte-identical (cols ", join(keep, ","), ")")
        else
            println("  FAIL  $stem physics changed in ", length(bad), " cell(s), e.g. row ",
                    bad[1][1], " col ", bad[1][2], ": ", a[bad[1][1]][bad[1][2]], " -> ",
                    b[bad[1][1]][bad[1][2]]); nfail += 1
        end
    end

    reff = Dict((r[1], r[2]) => parse(Float64, r[6]) for r in read_table(joinpath(REFDIR, "benchmarks.tsv"))[2:end])
    newf = Dict((r[1], r[2]) => parse(Float64, r[6]) for r in read_table(joinpath(scratch, "benchmarks.tsv"))[2:end])
    for k in sort(collect(keys(reff)))
        haskey(newf, k) || (println("  WARN  factor missing: ", k[1], " / ", k[2]); nwarn += 1; continue)
        d = pct(reff[k], newf[k])
        abs(d) <= TOL_FACTOR && continue
        println("  WARN  speedup ", k[1], " / ", k[2], ": ", round(reff[k]; digits = 2), " -> ",
                round(newf[k]; digits = 2), " (", round(d; digits = 1), " %, tol ±$TOL_FACTOR %)")
        nwarn += 1
    end
    println("  (data kept in ", scratch, ")")
    return nfail, nwarn
end

function do_check(quick, strict, notests)
    ctxp = joinpath(REFDIR, "context-$TAG.tsv")
    if isfile(ctxp)
        ref = Dict(r[1] => r[2] for r in read_table(ctxp)[2:end])
        println("reference: julia ", get(ref, "julia", "?"), ", context '", get(ref, "context", "?"),
                "', recorded ", get(ref, "date", "?"))
        println("now      : julia ", VERSION, ", context '", context(), "'")
        if get(ref, "context", "") != context()
            println("NOTE: different shell context — treat every TIMING line as advisory (see header).")
        end
    end
    println()
    println("unit suites")
    ft = 0
    if notests
        println("  SKIP  (--no-tests)")
    else
        ft = count(!ok for (_, ok) in run_tests())
    end
    println()
    println("examples")
    f1, w1 = check_examples()
    println()
    println("spin benchmarks")
    f2, w2 = quick ? (println("  SKIP  (--quick)"); (0, 0)) : check_benchmarks()

    nfail, nwarn = ft + f1 + f2, w1 + w2
    println()
    println("="^72)
    println(nfail == 0 ? "CORRECTNESS: PASS" : "CORRECTNESS: FAIL ($nfail gate(s))",
            "   timing notes: $nwarn")
    println("="^72)
    return (nfail > 0 || (strict && nwarn > 0)) ? 1 : 0
end

function main()
    quick   = "--quick"    in ARGS
    strict  = "--strict"   in ARGS
    notests = "--no-tests" in ARGS
    exit("--record" in ARGS ? do_record(quick, notests) : do_check(quick, strict, notests))
end

main()
