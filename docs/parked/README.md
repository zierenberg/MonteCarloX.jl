# Parked documentation pages

Pages written for the pre-0.4 docs tree that are **not** in `docs/make.jl`'s `pages` and
therefore not built. They are kept verbatim as source material for the rewrite in progress:
`docs/src/algorithms/index.md` is the finished shape, the remaining class pages still have to
catch up.

Nothing here is reachable from the built docs, and no `@docs` block lives here any more — the
docstrings these pages used to host were moved to live pages, so the build resolves every
`@ref`. Mine the prose, then delete the file.

| File | Replaces / replaced by |
|---|---|
| `multicanonical.md` | the long multicanonical theory page; the built text is now split between `algorithms/logweights.md` and the short recipe in `algorithms/catalogue/multicanonical.md`. The theory has no built home yet. |
| `weights.md` | superseded by `algorithms/logweights.md`. |
| `templates/` | the seven algorithm-template pages, superseded by `algorithms/index.md` plus `algorithms/catalogue/`. |
