push!(LOAD_PATH,"../src/")
using Documenter, Literate, MonteCarloX
using StatsBase   # for `StatsBase.weights` / `StatsBase.Histogram` @docs entries

# --- Logo: copy from top-level /logo into Documenter's assets folder ---
let
    src = joinpath(@__DIR__, "..", "logo", "logo.png")
    dst = joinpath(@__DIR__, "src", "assets", "logo.png")
    isfile(src) && cp(src, dst; force=true)
end

# --- Literate: process examples (single source: the top-level examples/) ---
generated_dir = joinpath(@__DIR__, "src", "generated")

# Examples read (and, when run standalone, write) their cached data here.
ENV["MCX_EXAMPLE_DATA"] = abspath(joinpath(@__DIR__, "src", "data"))

# Plotting defaults for docs rendering (transparent backgrounds, etc.).
include(joinpath(@__DIR__, "..", "examples", "defaults.jl"))

# Every runnable example lives in the top-level examples/. Light ones execute at
# build; heavy ones cache their outcome into docs/src/data/ and only reload. Skipped:
# parallel (_mpi/_threads) reference scripts, incomplete todos/, the smoke runner, the
# plotting defaults, and reweighting (kept as a script — no docs page yet). external/ needs
# Sunny, so its pages are rendered with their output baked in by
# `examples/precompute.jl --external` and committed under docs/src/external/; this build only
# includes them.
if get(ENV, "DOCS_SKIP_GENERATED", "false") != "true"
    example_dir = joinpath(@__DIR__, "..", "examples")
    skip_files  = ("reweighting.jl", "defaults.jl", "runtests.jl", "precompute.jl",
                   "benchtimes.jl")   # a timing harness, not an example: it `include`s runtests.jl
    skip_dirs   = ("todos", "external")
    for (root, dirs, files) in walkdir(example_dir)
        # `continue` on a parent does not prune its children: walkdir still yields
        # external/sunny, whose basename is not in skip_dirs. Test the whole relative path.
        any(in(skip_dirs), splitpath(relpath(root, example_dir))) && continue
        for file in files
            endswith(file, ".jl")         || continue
            endswith(file, "_mpi.jl")     && continue
            endswith(file, "_threads.jl") && continue
            file in skip_files            && continue
            Literate.markdown(joinpath(root, file), generated_dir; documenter = true)
        end
    end

    # The benchmark pages: same Literate pipeline, heavy runs cached in docs/src/data (the
    # reference packages and the C compiler are only needed when regenerating — never at docs
    # build). The overview is the landing page; benchmark_all is the spin-systems subpage.
    for f in ("benchmark_overview.jl", "benchmark_all.jl")
        Literate.markdown(joinpath(@__DIR__, "..", "benchmarks", f), generated_dir; documenter = true)
    end
end

# Parallelism is taught inline: muca_Ising2D and pt_Ising2D carry precomputed threads/MPI
# sections (their caches live in docs/src/data). The standalone `*_mpi.jl` / `*_threads.jl`
# scripts stay as full downloadable templates and are deliberately NOT rendered here (the
# walkdir above skips them), so users can copy and run them as-is on a cluster.

# --- Documenter ---
# Strict by default: a failed `@example`, a dangling `@ref` or an undocumented export is an
# error, not a warning. `DOCS_STRICT=false` relaxes it for fast local iteration.
strict_docs = get(ENV, "DOCS_STRICT", "true") != "false"
draft_docs  = get(ENV, "DOCS_DRAFT",  "false") == "true"

makedocs(;
    modules = [MonteCarloX],
    format = Documenter.HTML(;
        assets = ["assets/custom.css", "assets/custom.js"],
        collapselevel = 1,
        # plot-heavy example pages: inline the SVG outputs instead of the file-fallback
        # (which warns), and don't cap page size.
        example_size_threshold = nothing,
        size_threshold = nothing,
        size_threshold_warn = nothing,
    ),
    draft = draft_docs,
    doctest = strict_docs,
    checkdocs = strict_docs ? :exports : :none,
    warnonly = !strict_docs,
    pages = [
        "Home" => "index.md",
        "Getting Started" => [
            "Start Here"          => "getting_started/index.md",
            "Choose an Algorithm" => "getting_started/choose_algorithm.md",
            "Domain Routes"       => "getting_started/domain_examples.md",
            "Bring Your Own Model"=> "getting_started/build_your_own_system.md",
        ],
        "Algorithms" => [
            "Overview"          => "algorithms/index.md",
            "Targets"           => "algorithms/targets.md",
            "Samplers"          => "algorithms/samplers.md",
            "Populations"       => "algorithms/populations.md",
            "Algorithm Catalogue" => [
                "Overview" => "algorithms/catalogue.md",
                "Shared Sampling Problem" => "algorithms/catalogue/target.md",
                "Gradient and Adaptive MCMC" => "algorithms/catalogue/advanced_mcmc.md",
                "Annealed Importance Sampling" => "algorithms/catalogue/annealed_importance.md",
                "Biasing and Annealing" => "algorithms/catalogue/biasing.md",
                "Independent Sampling" => "algorithms/catalogue/independent.md",
                "Gibbs and Heat Bath" => "algorithms/catalogue/gibbs.md",
                "Gillespie" => "algorithms/catalogue/gillespie.md",
                "Metropolis, Metropolis–Hastings, and Glauber" => "algorithms/catalogue/metropolis.md",
                "Microcanonical" => "algorithms/catalogue/microcanonical.md",
                "Multicanonical" => "algorithms/catalogue/multicanonical.md",
                "N-fold Way" => "algorithms/catalogue/n_fold_way.md",
                "Parallel Multicanonical" => "algorithms/catalogue/parallel_multicanonical.md",
                "Population Annealing" => "algorithms/catalogue/population_annealing.md",
                "Replica Exchange" => "algorithms/catalogue/replica_exchange.md",
                "Stochastic Approximation Monte Carlo" => "algorithms/catalogue/samc.md",
                "Wang–Landau" => "algorithms/catalogue/wang_landau.md",
            ],
        ],
        "Infrastructure" => [
            "Overview"       => "infrastructure/index.md",
            "Measurements"   => "infrastructure/measurements.md",
            "Diagnostics"    => "infrastructure/diagnostics.md",
            "Error analysis" => "infrastructure/error_analysis.md",
            "Reweighting"    => "infrastructure/reweighting.md",
            "Checkpointing"  => "infrastructure/checkpointing.md",
            "Binned data"    => "infrastructure/binned.md",
        ],
        "Examples" => [
            "Monte Carlo integration" => "generated/integration.md",
            "Markov Chain Monte Carlo" => [
                "Standard MCMC algorithms (Ising 2D)" => "generated/mcmc_Ising2D.md",
                "Glauber (nonreciprocal Ising 2D)"    => "generated/glauber_nonreciprocal_Ising2D.md",
                "Parallel Tempering (Ising 2D)"       => "generated/pt_Ising2D.md",
                "Multicanonical (Ising 2D)"           => "generated/muca_Ising2D.md",
                "Wang-Landau (Ising 2D)"              => "generated/wl_Ising2D.md",
                "Multicanonical (Blume-Capel)"        => "generated/muca_BlumeCapel.md",
                "Multicanonical (LJ gas)"             => "generated/muca_LJgas.md",
                "Multicanonical (Ornstein-Uhlenbeck)" => "generated/muca_OU.md",
                "Multicanonical (sum of Gaussians)"   => "generated/muca_sum_gaussian.md",
            ],
            "Kinetic Monte Carlo" => [
                "Birth-Death (Gillespie)"             => "generated/gillespie_birth_death.md",
                "Dimerization (Gillespie)"            => "generated/gillespie_dimerization.md",
                "Poisson Process (Gillespie)"         => "generated/kmc_poisson.md",
                "Contact Process (Gillespie)"         => "generated/contact_process.md",
                "Hawkes Process"                      => "generated/hawkes_process.md",
                "Spiking Network (event queue)"       => "generated/spiking_network.md",
            ],
            "Inference" => [
                "Coin Flip"                           => "generated/coin_flip.md",
                "Conjugate Gaussian"                  => "generated/gaussian.md",
                "Eight Schools (hierarchical)"        => "generated/eight_schools.md",
                "SIR (dynamical model)"               => "generated/sir.md",
                "House Price Prediction"              => "generated/house_price_prediction.md",
            ],
            "Infrastructure" => [
                "Checkpointing"                       => "generated/checkpointing.md",
                "Checkpointing (Ising 2D)"            => "generated/checkpoint_Ising2D.md",
            ],
            "External" => [
                "Sunny.jl" => [
                    "Heisenberg"                       => "external/sunny_heisenberg.md",
                    "Ising"                             => "external/sunny_ising.md",
                    "Parallel Tempering"                => "external/sunny_pt.md",
                    "Wang-Landau"                       => "external/sunny_wl.md",
                    "Replica-Exchange Wang-Landau"      => "external/sunny_rewl.md",
                ],
            ],
        ],
        "Benchmarks" => [
            "Overview"      => "generated/benchmark_overview.md",
            "Spin systems"  => "generated/benchmark_all.md",
        ],
    ],
    sitename = "MonteCarloX",
    authors = "Johannes Zierenberg & Martin Weigel",
)

deploydocs(
    repo = "github.com/zierenberg/MonteCarloX.jl.git",
)
