#### Precompute what the docs build must not compute ####
#
#     julia --project=examples examples/precompute.jl                 # data and external pages
#     julia --project=examples examples/precompute.jl --data          # only the cached data
#     julia --project=examples examples/precompute.jl --external      # only the external pages
#     julia --project=examples examples/precompute.jl --external --rerun   # and recompute them
#     julia --project=examples examples/precompute.jl --filter muca   # a subset, by name
#
# Two kinds of artifact, both tracked in the repository, both read by `docs/make.jl` as they
# stand:
#
#   docs/src/data/*.tsv      results a heavy example reloads instead of recomputing. Every
#                            example owns its own cache and its own `--rerun` gate; this drives
#                            them all in one go.
#
#   docs/src/external/*.md   pages whose example needs a project the docs environment does not
#                            have (Sunny). Rendered here with their output baked in, so the docs
#                            build itself needs no Sunny and cannot be broken by one.
#
# The docs build runs Literate and Documenter and nothing else. Anything expensive, anything
# needing a foreign environment, happens here, on purpose, when you ask for it.

const REPO     = normpath(joinpath(@__DIR__, ".."))
const EXAMPLES = @__DIR__
const DATADIR  = joinpath(REPO, "docs", "src", "data")
const PAGEDIR  = joinpath(REPO, "docs", "src", "external")
const EXTERNAL = joinpath(EXAMPLES, "external", "sunny")

const SKIP_FILES = ("defaults.jl", "runtests.jl", "benchtimes.jl", "precompute.jl",
                    "reweighting.jl")
const SKIP_DIRS  = ("todos", "external")

# `addenv`, never `setenv`: with pairs, `setenv` REPLACES the child's whole environment, which
# drops `GKSwstype` and leaves GR free to open a Qt window and block the run forever.
child(cmd, project) = addenv(Cmd(`$(Base.julia_cmd()) --project=$(project) $(cmd)`; dir = REPO),
                             "MCX_EXAMPLE_DATA" => DATADIR,
                             "GKSwstype"        => "100")   # headless GR: write files, no window

filter_pattern() = (i = findfirst(==("--filter"), ARGS);
                    i === nothing ? nothing : ARGS[i + 1])

function discover(root)
    scripts = String[]
    for (dir, _, files) in walkdir(root)
        any(d -> d in SKIP_DIRS, splitpath(relpath(dir, root))) && continue
        for f in files
            endswith(f, ".jl")                || continue
            endswith(f, "_mpi.jl")            && continue
            endswith(f, "_threads.jl")        && continue
            f in SKIP_FILES                   && continue
            push!(scripts, joinpath(dir, f))
        end
    end
    return sort!(scripts)
end

selected(paths, pattern) = pattern === nothing ? paths : filter(p -> occursin(pattern, p), paths)

# Each example is its own process: one failure cannot poison the next, and compilation does not
# leak between them.
function run_example(path, project)
    name = relpath(path, EXAMPLES)
    print(rpad(name, 48))
    cmd = child(`$(path) --rerun`, project)
    secs = @elapsed ok = success(pipeline(ignorestatus(cmd);
                                          stdout = devnull, stderr = devnull))
    println(ok ? "ok  $(round(secs; digits = 1)) s" : "FAILED  $(round(secs; digits = 1)) s")
    return ok
end

# The external pages are rendered, not just run: Literate executes each one in its own project
# and writes the output into the page, which is what lets the docs build stay free of Sunny.
# `--rerun` has to be forwarded: Literate runs each page in-process, so the page's own cache gate
# reads the CHILD's ARGS. Without it `--external` can only ever re-render from the cached TSV,
# never recompute the physics -- the cache had to be deleted by hand to force a real run.
function render_external(paths; rerun = false)
    mkpath(PAGEDIR)
    script = """
        $(rerun ? "push!(ARGS, \"--rerun\")" : "")
        using Literate
        for f in $(repr(paths))
            Literate.markdown(f, $(repr(PAGEDIR)); documenter = true, execute = true)
        end
        """
    cmd = child(`-e $(script)`, EXTERNAL)
    return success(pipeline(ignorestatus(cmd); stdout = stdout, stderr = stderr))
end

function main()
    pattern  = filter_pattern()
    want     = (data = !("--external" in ARGS), external = !("--data" in ARGS))
    failures = String[]

    if want.data
        scripts = selected(discover(EXAMPLES), pattern)
        println("\n── data caches → $(relpath(DATADIR, REPO)) ($(length(scripts)) examples)")
        for path in scripts
            run_example(path, EXAMPLES) || push!(failures, relpath(path, EXAMPLES))
        end
    end

    if want.external
        pages = selected(filter(f -> endswith(f, ".jl"), readdir(EXTERNAL; join = true)), pattern)
        println("\n── external data → $(relpath(DATADIR, REPO)) ($(length(pages)) scripts)")
        for p in pages
            println("  ", relpath(p, EXAMPLES))
        end
        rerun = "--rerun" in ARGS || "--reset" in ARGS
        ok = all(run_example(p, EXTERNAL) for p in pages)
        ok || push!(failures, "external data")
    end

    println()
    if isempty(failures)
        println("precompute complete; commit the changed artifacts to make them the reference")
    else
        println("FAILED: ", join(failures, ", "))
    end
    return isempty(failures) ? 0 : 1
end

exit(main())
