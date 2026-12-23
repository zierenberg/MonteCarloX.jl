## docs/src/examples/runtests.jl
##
## Smoke tests for all examples. Run via:
##   julia --project=docs docs/src/examples/runtests.jl
##
## Environment variables:
##   MCX_SMOKE=true    — enable smoke mode (also triggered by MCX_CI=true)

using Pkg
Pkg.activate(@__DIR__)
Pkg.instantiate()

const EXAMPLES_DIR = @__DIR__
const SMOKE_MODE   = get(ENV, "MCX_SMOKE", get(ENV, "MCX_CI", "false")) == "true"

## -----------------------------------------------------------------------
## Helpers
## -----------------------------------------------------------------------

function sanitize_src_code(code::AbstractString)
    ## strip lines ending in #src
    lines = filter(split(code, '\n')) do line
        !endswith(rstrip(line), "#src")
    end
    return join(lines, '\n')
end

function run_script(path::String; smoke::Bool=false)
    println("\n=== $(relpath(path, EXAMPLES_DIR)) ===")
    code = read(path, String)
    code = sanitize_src_code(code)
    mod  = Module(Symbol("MCXExample_", hash(path)))
    Base.include_string(mod, code, basename(path))
end

## -----------------------------------------------------------------------
## Discovery — skips _mpi files, _threads files, defaults.jl, runtests.jl
## -----------------------------------------------------------------------

function discover_scripts(root::String)
    scripts = String[]
    for (dir, _, files) in walkdir(root)
        "todos" in splitpath(dir) && continue   # incomplete/experimental drafts, not built
        "external" in splitpath(dir) && continue   # isolated optional env with external deps
        for f in files
            endswith(f, ".jl")             || continue
            f == "runtests.jl"             && continue
            f == "benchtimes.jl"           && continue   # a runner, not an example
            f == "precompute.jl"           && continue   # a runner too: it runs all of these
            f == "defaults.jl"             && continue
            occursin("_mpi", lowercase(f)) && continue
            occursin("_threads", lowercase(f)) && continue
            ## checkpointing uses Serialization which cannot restore types
            ## defined in anonymous modules (the include_string(Module(),...) pattern)
            occursin("checkpointing", lowercase(f)) && continue
            push!(scripts, joinpath(dir, f))
        end
    end
    return sort!(scripts)
end

## -----------------------------------------------------------------------
## Main
## -----------------------------------------------------------------------

function main()
    scripts = discover_scripts(EXAMPLES_DIR)
    isempty(scripts) && error("No examples found under $(EXAMPLES_DIR)")

    println("Smoke mode : ", SMOKE_MODE)
    println("Examples   : ", length(scripts))

    n_pass = 0
    n_fail = 0

    for path in scripts
        try
            run_script(path; smoke=SMOKE_MODE)
            println("  ✓")
            n_pass += 1
        catch e
            println("  ✗")
            @warn "Failed: $(relpath(path, EXAMPLES_DIR))" exception=(e, catch_backtrace())
            n_fail += 1
        end
    end

    println("\nResults: $n_pass passed, $n_fail failed out of $(n_pass + n_fail)")
    n_fail > 0 && exit(1)
end

# Only run the suite when invoked as a script: `benchtimes.jl` includes this file to reuse
# `discover_scripts` and its skip rules, so the two runners can never disagree about which
# examples exist.
if abspath(PROGRAM_FILE) == @__FILE__
    main()
end