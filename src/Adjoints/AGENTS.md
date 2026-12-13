# src/Adjoints/ - Agent Instructions

Adds to `src/AGENTS.md` and the root `AGENTS.md`.

- Submodules, in dependency order: core -> `Footprint` -> `Inversion`
  (`ObservationBinding`, `Solver`).
- Bitwise-identical gradients and their harness, and forward/adjoint mirrors:
  `src/AGENTS.md`, Cross-cutting physical contracts.
- Tape storage and records live in `src/Tape/`; read `src/Tape/AGENTS.md`
  before editing there.

More in [`src/Adjoints/README.md`](README.md).
