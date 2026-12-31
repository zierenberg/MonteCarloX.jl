# Changelog

All notable changes to MonteCarloX.jl will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.4.0] - 2026-12-31

A restructuring release, **breaking throughout**: names, types and call signatures changed across
the whole package and most carry no deprecation path. Read it as a new API rather than an upgrade.

Its purpose was to collapse several parallel vocabularies into one. A sampling target is an
`AbstractLogWeight`, unnormalized, and the physics names are constructors over it rather than
types of their own — so a Boltzmann weight, a multicanonical table and a log-posterior differ in
their terms, not in their kind. Samplers are split by the primitive they offer, `accept!`,
`select!` or `step!`, instead of by the physics they implement, which is what lets an adaptive
weight, a replica ladder and a kinetic event source compose without any of them knowing about the
others. Several chains run together as a `Population`, over threads or MPI behind the same script.
Recorded data flows through `Measurements` into estimators that take a trace and return a number,
WHAM among them rather than a collective of its own.

Model-specific vocabulary moved out: what only a lattice model needs — the site interface, the
flat-histogram update rules keyed to a spin flip — now lives in MCXSpins, so MonteCarloX carries no
notion of a site.

The aim throughout was a surface a reader can hold in their head: fewer generics, each meaning the
same thing at every layer. What is still open is tracked as issues.

## [0.3.0] - 2026-08-25

### Added
- benchmarks
- inference use cases (still experimental)
- reweighting
- extension to include Distributions.jl
- on-compile checks that could break usage: e.g. if using dx API for Metropolis the logweight has to be linear

### Changed
- documentation incl. real examples that are precomputed
- cleanup in algorithms
- organization of system modules (long-term goal is to have them external)
- organization of algorithms, ensembles, etc
- accept API clear and concise
- restructured event handlers (kMC)

## [0.2.0] - 2026-06-08

### Added
- Parallel tempering algorithm with support for diverse parallelization backends (threads, Distributed, MPI)
- Message-passing backend for parallel algorithms
- Multicanonical sampling with parallelization support
- Advanced multicanonical helpers (weight updates, convergence diagnostics)
- Binning utilities for histogram-based analysis
- `logweight` helper functions for common ensemble compositions
- Comprehensive example gallery: Bayesian inference (coin flip, house price prediction, eight schools), stochastic processes (Poisson, dimerization, Ornstein-Uhlenbeck), large deviation theory, and spin systems
- Literate.jl-based examples that auto-generate documentation and can be run interactively
- Documenter.jl-based documentation with guides and API reference
- Companion package scaffolding for `MCXSoftMatter` (off-lattice particles and bead-spring polymers) and `MCXLatticeMatter` (lattice polymers with translate/slither/pivot/double-bridge moves)

### Changed
- Refactored API around ensemble-based design (Boltzmann, Multicanonical ensembles)
- Reorganized code structure and file naming conventions
- Reorganized and verified tests (unit and some math tests)
- Corrected energy caching along the importance-sampling path
- Tightened argument validation (e.g., error on non-positive step counts)
- Tightened `[compat]` bounds and set `julia = "1.10"` in preparation for registration

## [0.1.0] - Initial release

### Added
- Core Monte Carlo algorithms: Metropolis, heat bath, Gillespie, importance sampling
- Kinetic Monte Carlo
- MCXSpins subpackage (Ising 2D, Blume-Capel models)
- Multicanonical sampling
- Basic measurement utilities
- Binned data structures
