# src/Adjoints/ - Agent Instructions

Adds to `src/AGENTS.md` and the root `AGENTS.md`.

- Submodules, in dependency order: core -> `Footprint` -> `Inversion`
  (`ObservationBinding`, `Solver`).
- Adjoint and tape changes that are not meant to change gradients keep them
  bitwise identical on CPU (Float64 and Float32, one thread):
  `test/core/test_cs_adjoint_tape_bitwise.jl` runs
  `test/helpers/cs_adjoint_tape_harness.jl`; its committed digests are checked
  only on the reference host, so elsewhere A/B with `--record` on main and
  `--check` on the branch (see `test/README.md`). GPU gradients can differ in
  the last bits run to run (atomic adds), so bitwise checks run on CPU.
- Forward and adjoint stay mirrors: if a folder README lists a mirror for a
  file, change both or state why not; a new operator declares its adjoint
  support or refusal (rule 12 of `.agents/skills/atmostransport-julia/SKILL.md`).
- Tape storage and records live in `src/Tape/`; read `src/Tape/AGENTS.md`
  before editing there.

More in `src/Adjoints/README.md`: File Map, Shared helpers owned here,
Forward<->adjoint mirrors.
