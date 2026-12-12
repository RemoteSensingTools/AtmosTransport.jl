# src/Tape/ - Agent Instructions

Adds to `src/AGENTS.md` and the root `AGENTS.md`.

- mmap tape storage needs an explicit directory on a large local ext4/XFS
  disk. `MmapCSTapeStorage(dir)` has no default directory and never uses
  `/tmp` implicitly.
- Bitwise-identical gradients and their harness: `src/AGENTS.md`,
  Cross-cutting physical contracts.

More in [`src/Tape/README.md`](README.md).
