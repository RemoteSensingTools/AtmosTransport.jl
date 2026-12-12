# src/Tape/ - Agent Instructions

Adds to `src/AGENTS.md` and the root `AGENTS.md`.

- mmap tape storage needs an explicit directory on a large local ext4/XFS
  disk. `MmapCSTapeStorage(dir)` has no default directory and never uses
  `/tmp` implicitly.
- Tape changes that are not meant to change gradients keep them bitwise
  identical on CPU; the rule and its harness are in `src/Adjoints/AGENTS.md`.

More in `src/Tape/README.md`: Entry Points, Common Tasks, Invariants,
Forward<->adjoint mirrors.
