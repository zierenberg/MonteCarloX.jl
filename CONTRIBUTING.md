# Contributing

## Before a PR

```bash
julia --project=. -e 'using Pkg; Pkg.test()'        # unit suite
julia --project=docs docs/make.jl                    # docs build
julia benchmarks/regression.jl --quick --no-tests    # examples + byte-identical caches
```

`CORRECTNESS: PASS` is the verdict. Timings are advisory and not portable — a loaded machine
shifts every compute-heavy example by the same factor.

The timing reference is **per machine and never committed**. Run `julia benchmarks/regression.jl
--record` once locally to create yours; until then the timing comparison SKIPs and correctness
still decides the exit code.

## When to recompute

| You changed | Also run |
|---|---|
| anything under `src/` | all three above |
| a gated example | the gate; caches must stay byte-identical |
| a cross-rank path (`exchange!`, `resample!`, collectives) | `MCX_TEST_MPI=true julia --project=. -e 'using Pkg; Pkg.test()'` |
| a heavy example's physics | `julia --project=examples examples/precompute.jl --data`, commit the new `docs/src/data/*.tsv` |
| `examples/external/sunny/` | `julia --project=examples examples/precompute.jl --external`, commit `docs/src/external/*.md` |
| a benchmark's physics | `julia benchmarks/regression.jl --record`, commit `docs/src/data/bench_*.tsv` — the published artifact *is* the gate's reference, so there is one copy to keep straight |
| random streams, on purpose | `julia benchmarks/regression.jl --record` in the same commit, diff reviewed |

## Notes

- Docs build on pull requests and are **strict**: a failed `@example`, a dangling `@ref` or an
  undocumented export fails the build. `DOCS_STRICT=false` relaxes it for local iteration.
- The gate's cache check is the only test of the seam between MonteCarloX and the model packages.
- Sunny is pinned to a commit, not a release; see `examples/external/sunny/Project.toml`.
