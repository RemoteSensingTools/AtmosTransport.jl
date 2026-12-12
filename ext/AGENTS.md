# ext/ - Agent Instructions

Adds to the root `AGENTS.md`.

- GPU extensions load when `using CUDA`, `using AMDGPU`, or `using Metal` happens before
  `using AtmosTransport`; `scripts/run_transport.jl` preloads the requested
  backend from `[architecture].backend`. Metal GPU runs require Float32.
- Kernels and single precision: `.agents/skills/atmostransport-julia/kernels.md`
  and `float32.md`.
- Any change to a `.jl` file here, comments included, needs the regenerated
  code map:
  `julia --startup-file=no --project=test scripts/checks/check_structure.jl --write-code-map`
  (see `src/AGENTS.md`, Layering, structure check and code map).

`ext/` has no README. The backend helpers are in `src/Architectures.jl`; how
kernels are launched is in `docs/src/concepts/architecture.md`.
