#### Wall-clock timing of every runnable example ####
#
# Records how long each example takes ON THIS MACHINE and stores the result in the
# repository, so the numbers survive as a reference across API changes.
#
#     julia --project=examples examples/benchtimes.jl
#     julia --project=examples examples/benchtimes.jl --filter muca
#     julia --project=examples examples/benchtimes.jl --keep-cache
#     julia --project=examples examples/benchtimes.jl --in-place
#     julia --project=examples examples/benchtimes.jl --compare
#
# Output: benchmarks/timings/<machine>.tsv — one file per machine, overwritten on each run.
# Git keeps the history, so committing after a run is what makes a timing a reference.
#
# What it measures, and what it does not. Each example runs in its OWN julia process, so
# one example's compilation and GC cannot leak into the next and a failure cannot poison
# the rest. The seconds therefore include process start and package load: the
# `__load_core__` / `__load_full__` rows bracket that floor on this machine.
#
# These are coarse, integration-level numbers. Measured run-to-run spread on an idle
# machine is about +-5% per example (~1% on the total), and all but four examples are
# dominated by the ~3 s package-load floor rather than by sampling — only
# glauber_nonreciprocal_Ising2D, muca_LJgas, muca_OU and muca_sum_gaussian carry enough
# compute to show a kernel change at all. So this catches a 10x regression, a type
# instability or an allocation in a hot loop; a few percent in an accept! kernel is
# invisible here. Use benchmarks/benchmark_all.jl for that.
#
# Caches. By default `--rerun` is passed to every example AND `MCX_EXAMPLE_DATA` points at
# a scratch directory seeded with a copy of docs/src/data, so every cached result is
# genuinely recomputed without touching the tracked TSVs. Pass --in-place to regenerate
# those on purpose, or --keep-cache to time the load-from-cache path instead.
#
# --compare additionally diffs every recomputed cache against its tracked counterpart.
# Examples use fixed seeds, so an API change that preserves the random streams must leave
# all of them byte-identical: a stronger regression gate than any timing. The scratch
# directory is kept (its path is printed) so differing files can be inspected. Under
# --compare the scratch dir is NOT pre-seeded, so only files the run actually wrote are
# compared; with --filter the rest are reported as "not regenerated".
#
# A full run covers 23 of the 43 tracked caches. The other 20 are out of scope here and
# each has its own runner: 6 benchmark caches (bench_*.tsv, benchmarks.tsv) need the
# reference packages and a C compiler, 4 come from the *_mpi.jl / *_threads.jl scripts
# that discovery deliberately skips, and 10 from examples/external/sunny, which lives in
# its own environment. "20 not regenerated" on a full run is therefore expected, not a
# failure.

include("runtests.jl")   # reuse discover_scripts + its skip rules

const REPO       = normpath(joinpath(EXAMPLES_DIR, ".."))
const REPO_DATA  = joinpath(REPO, "docs", "src", "data")
const TIMING_DIR = joinpath(REPO, "benchmarks", "timings")

sanitize(s) = replace(String(s), r"[^A-Za-z0-9._-]" => "-")

function git_describe()
    try
        sha   = strip(read(`git -C $REPO rev-parse --short HEAD`, String))
        br    = strip(read(`git -C $REPO rev-parse --abbrev-ref HEAD`, String))
        dirty = isempty(strip(read(`git -C $REPO status --porcelain`, String))) ? "" : "+dirty"
        return "$sha ($br)$dirty"
    catch
        return "unknown"
    end
end

# One example, one process. Output goes to a log beside the scratch data so a failure can
# be diagnosed after the fact.
function time_script(path::String, datadir::String, logdir::String; rerun::Bool=true)
    args = rerun ? ["--rerun"] : String[]
    cmd  = `$(Base.julia_cmd()) --startup-file=no --project=$(EXAMPLES_DIR) $(path) $(args)`
    env  = copy(ENV)
    env["GKSwstype"]        = "100"      # headless GR: never try to open a window
    env["MCX_EXAMPLE_DATA"] = datadir
    log = joinpath(logdir, sanitize(relpath(path, EXAMPLES_DIR)) * ".log")
    mkpath(dirname(log))
    t0 = time()
    ok = open(log, "w") do io
        success(pipeline(setenv(cmd, env); stdout = io, stderr = io))
    end
    return time() - t0, ok, log
end

# Process start plus package load, bracketed: every example pays at least `core`, and the
# plotting ones pay about `full`. Reported as rows, NOT subtracted — an example lighter than
# `full` would otherwise show a negative compute time.
function load_floor(datadir::String, logdir::String, name::String, body::String)
    script = joinpath(datadir, "__floor__.jl")
    write(script, body)
    secs, ok, _ = time_script(script, datadir, logdir; rerun = false)
    rm(script; force = true)
    return (name, secs, ok)
end

function main_bench()
    rerun   = !("--keep-cache" in ARGS)
    inplace = "--in-place" in ARGS
    filt    = let i = findfirst(==("--filter"), ARGS)
        (i === nothing || i == length(ARGS)) ? "" : ARGS[i + 1]
    end

    scripts = discover_scripts(EXAMPLES_DIR)
    ## Never run the runner: discovery already skips it by name, but a rename would
    ## otherwise make this script spawn itself, and each child would do the same.
    scripts = filter(p -> abspath(p) != abspath(@__FILE__), scripts)
    isempty(filt) || (scripts = filter(p -> occursin(filt, p), scripts))
    isempty(scripts) && error("no examples matched --filter $filt")

    compare = "--compare" in ARGS
    datadir = inplace ? abspath(REPO_DATA) : mktempdir(; cleanup = !compare)
    logdir  = joinpath(datadir, "logs")
    ## Seed the scratch copy so --keep-cache is meaningful. NOT under --compare: a seeded
    ## file an example never rewrote would compare as "identical" and hide the real signal.
    if !inplace && !compare && isdir(REPO_DATA)
        for f in readdir(REPO_DATA)
            src = joinpath(REPO_DATA, f)
            isfile(src) && cp(src, joinpath(datadir, f); force = true)
        end
    end

    println("examples : ", length(scripts))
    println("mode     : ", rerun ? "--rerun" : "--keep-cache",
            ", ", inplace ? "caches IN PLACE (docs/src/data)" : "caches in $datadir")
    println()

    report(name, secs, ok) =
        println("  ", rpad(name, 52), lpad(round(secs; digits = 3), 9), " s",
                ok ? "" : "   FAILED")

    rows = Tuple{String,Float64,Bool}[
        load_floor(datadir, logdir, "__load_core__", "using MonteCarloX\n"),
        load_floor(datadir, logdir, "__load_full__", "using MonteCarloX, MCXSpins, Plots\n"),
    ]
    for (n, s, o) in rows
        report(n, s, o)
    end
    for path in scripts
        name = relpath(path, EXAMPLES_DIR)
        secs, ok, log = time_script(path, datadir, logdir; rerun = rerun)
        report(name, secs, ok)
        ok || println("      log: ", log)
        push!(rows, (name, secs, ok))
    end

    ## A filtered run must never overwrite the machine's reference file: it holds only the
    ## examples that matched, so it would silently destroy the full-run baseline.
    mkpath(TIMING_DIR)
    tag = sanitize(first(split(gethostname(), '.')))
    out = joinpath(TIMING_DIR, isempty(filt) ? tag * ".tsv" : tag * "-filter-" * sanitize(filt) * ".tsv")
    open(out, "w") do io
        println(io, "# MonteCarloX example timings")
        println(io, "# machine\t",  gethostname())
        println(io, "# cpu\t",      Sys.cpu_info()[1].model)
        println(io, "# cores\t",    length(Sys.cpu_info()))
        println(io, "# julia\t",    VERSION)
        println(io, "# threads\t",  Threads.nthreads())
        println(io, "# git\t",      git_describe())
        println(io, "# date\t",     Libc.strftime("%Y-%m-%dT%H:%M:%S", time()))
        println(io, "# mode\t",     rerun ? "--rerun" : "--keep-cache",
                                    ", one process per example, ",
                                    inplace ? "caches in place" : "caches in scratch")
        println(io, "# note\tseconds include process start and package load, bracketed by the __load_* rows")
        println(io, "example\tseconds\tstatus")
        for (name, secs, ok) in rows
            println(io, name, '\t', round(secs; digits = 3), '\t', ok ? "ok" : "FAILED")
        end
    end

    total  = sum(r[2] for r in rows)
    failed = count(!r[3] for r in rows)
    println()
    println("total ", round(total; digits = 1), " s over ", length(rows) - 2,
            " examples, ", failed, " failed")
    println("wrote ", relpath(out, REPO))

    if compare && !inplace
        same, differ, absent = String[], String[], String[]
        for f in sort(readdir(REPO_DATA))
            endswith(f, ".tsv") || continue
            ref, new = joinpath(REPO_DATA, f), joinpath(datadir, f)
            isfile(new) || (push!(absent, f); continue)
            push!(read(ref) == read(new) ? same : differ, f)
        end
        println()
        println("cache comparison vs docs/src/data: ", length(same), " identical, ",
                length(differ), " differing, ", length(absent), " not regenerated")
        for f in differ
            println("  DIFFERS  ", f)
        end
        println("recomputed data kept in ", datadir)
    end

    failed > 0 && exit(1)
end

main_bench()
