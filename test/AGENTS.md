# test/ - Agent Instructions

Adds to the root `AGENTS.md`.

- Tests should observe state through `get_tracer(state, name)` or
  `state.tracers.name`, not through input arrays cached before construction.
- Prefer focused test files around the touched module before running full
  `Pkg.test()`. Before pushing, run `scripts/dev/quick_gate.sh`: whitespace check,
  required-keyword call check, structure check, then the quick set plus the
  `--changed` topics (roughly 10 to 35 min, depending on the topics touched).
- Refactors must reproduce the golden outputs bit for bit: `julia --project=. test/golden/run_goldens.jl check <ref> <new>`
  (see `test/golden/README.md`); a change that alters results states its deltas.
  A golden check writes about 25 GB; use a large local disk and point `TMPDIR`
  there as well.
- A new `test/core/` file belongs to exactly one topic in `test/groups.toml`
  (`test/core/test_test_groups.jl` checks it). A test that reads `docs/` or
  `*.md` files also belongs to the quick set.
- The adjoint bitwise harness (`helpers/cs_adjoint_tape_harness.jl`) and its
  rule: `src/Adjoints/AGENTS.md`.

More in `test/README.md`: Usage, Quick set, topics, and the quick gate, CI and
merging, Adding a new test; and in `test/golden/README.md`.
