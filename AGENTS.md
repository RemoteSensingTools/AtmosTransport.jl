# AtmosTransport.jl - Agent Instructions

GPU-accelerated offline atmospheric transport model in Julia. Runs on lat-lon,
reduced-Gaussian and cubed-sphere grids driven by ERA5, GEOS (FP/IT) and
MERRA-2 meteorology, with mass-conserving advection, convection, and
boundary-layer diffusion. KernelAbstractions provides CPU/GPU portability.

This file holds the repository-wide rules for every coding agent. Each
`CLAUDE.md` is a symlink to the `AGENTS.md` beside it.

## Directory Instructions

The folders below have their own `AGENTS.md`. Before editing anything under
one of them, an agent MUST read that folder's file and every listed file
between the repository root and that folder; agents that do not load nested
files on their own depend on this list. Deeper files add to shallower ones;
they may refine but never relax the root rules, and on any other conflict the
deeper file takes precedence.

| Folder | Instructions | Scope |
|---|---|---|
| `src/` | [`src/AGENTS.md`](src/AGENTS.md) | include order and layering, structure check and code map, folder READMEs, cross-cutting physical contracts (level order and `cm` sign, dry-basis binaries and the `cm` closure, cubed-sphere panels, bitwise adjoint gradients, forward/adjoint mirrors), constants, imports and module names, constructors and GPU-aware structs, `GriddedIO`, new met drivers |
| `src/Preprocessing/` | [`src/Preprocessing/AGENTS.md`](src/Preprocessing/AGENTS.md) | pipeline order, Poisson balance before `cm`, GEOS mass fluxes, level order and moisture, spectral synthesis, ERA5 global-mean `ps` |
| `src/Operators/` | [`src/Operators/AGENTS.md`](src/Operators/AGENTS.md) | operator order, the `StepPlans` midpoint, new operators, invisible emissions |
| `src/Operators/Advection/` | [`src/Operators/Advection/AGENTS.md`](src/Operators/Advection/AGENTS.md) | ping-pong sweeps, cubed-sphere halos and seams, new advection schemes |
| `src/Adjoints/` | [`src/Adjoints/AGENTS.md`](src/Adjoints/AGENTS.md) | adjoint module order |
| `src/Tape/` | [`src/Tape/AGENTS.md`](src/Tape/AGENTS.md) | mmap tape storage directories |
| `test/` | [`test/AGENTS.md`](test/AGENTS.md) | observing state, focused tests and the quick gate, golden outputs, test topics |
| `ext/` | [`ext/AGENTS.md`](ext/AGENTS.md) | kernels, the code map |

How to add a directory-level file: `CONTRIBUTING.md`, Agent Instructions.

## Working Rules

- Probe before building. For any transform or loader, print shape, dtype, and a
  physically meaningful value; compare against an independent reference when
  possible.
- Evidence, not speculation. If output looks unphysical, treat it as a bug
  until measurements prove otherwise.
- Persistent docs record facts, not hypotheses. The rendered manual under
  `docs/src/` is the current documentation; dated memos preserve history.
- For transport bugs: read the reference implementation first, find the exact
  semantic diff, and make one evidence-backed change at a time.
- Before committing, check whether the diff changes public behavior, scripts,
  file maps, workflows, or setup; if so, update the relevant `README.md` or
  reference docs.
- Before committing any non-trivial change, review the diff critically and get
  an independent review (Codex or a separate Claude agent, never the
  implementer itself); physics changes get a physics-focused review.
- Physics is documented first: equations, rationale, references and the
  differences from TM5/GCHP go into the manual (`docs/src/theory/`,
  `docs/src/for_tm5_gchp_users/`) before or with the code.
- Prefer production fixes. If a shortcut is unavoidable, mark it `# HACK:` with
  a TODO and the intended clean replacement.

## First Commands

```bash
julia --project=. scripts/run_transport.jl config/runs/<config>.toml
julia --project=. scripts/diagnostics/inspect_transport_binary.jl <path.bin>
julia --project=. -e 'using Pkg; Pkg.test()'
```

Use the binary inspector before debugging runtime behavior. It reports topology,
mass basis, supported operators, and load-time consistency gates.

GPU extensions load when `using CUDA`, `using AMDGPU`, or `using Metal` happens before
`using AtmosTransport`; `scripts/run_transport.jl` preloads the requested
backend from `[architecture].backend`. Metal GPU runs require Float32.

## Layout

- Entry point: `scripts/run_transport.jl` ->
  `run_driven_simulation(cfg)` in `src/Models/Runner/DrivenRunner/DrivenRunner.jl`
- Active code lives in `src/`, tests in `test/`, tools in `scripts/`, configs
  in `config/`, and the maintained manual in `docs/src/`.
- File to focused test: `grep -rl <function> test/core`. Golden outputs of
  whole preprocessing and runtime cases are in `test/golden/` (see its README);
  check them before and after refactors.

## Rules For All Code

- Physics should dispatch on types, not on ad-hoc grid or scheme conditionals.
- Julia is column-major: for `A[i, j, k]`, `i` must be the innermost loop.
- Dry basis is the default runtime contract. Trace-gas VMRs are always dry
  VMRs, including column averages.
- Vertical tracer transport stays consistent with the air mass the model
  carries. At run time tracers move vertically only through `cm`, which the
  binary closes against the next window's `m` (explicit-`dm` closure,
  `src/AGENTS.md`); a uniform tracer that drifts vertically means `cm`, `m` and
  the horizontal fluxes disagree. Where layer interfaces come from `A + B·ps`
  (`endpoint_dry_mass!`, the pressure-overlap remaps, `_remap_hybrid_profile!`),
  the same interfaces define the layer masses in that balance; never mix them
  with layer masses from another source (GEOS `DELP` departs from `A + B·ps` by
  0.1–1 % per level, up to 250 Pa).

## Fast Failure Triage

| Symptom | First check |
|---|---|
| Transport is about 8x too slow | `[preprocessing].mass_flux_dt_seconds = 450` (GEOS sources; MFXC/MFYC are per dynamics step) |
| Extreme CFL or NaNs | vertical ordering, stale binary, or broken `cm` |
| About 10% mass loss per step | in-place sweep update |
| Panel-edge waves on cubed sphere | panel convention, flux rotation, or missing `[advection].scheme = "linrood"` |
| Surface emissions look invisible in column means | diffusion disabled |
| Uniform tracer drifts vertically (once 400 → about 535 ppm near the surface) | binary `cm` closure / replay; layer edges and layer masses from different definitions |
| Day-boundary continuity or replay warnings | regenerate binary with current preprocessor |

## Before Pushing And Merging

- Before pushing, run `scripts/dev/quick_gate.sh`; what it runs, the golden
  outputs a refactor must reproduce bit for bit (a change that alters results
  states its deltas), and their disk needs are in `test/AGENTS.md`.
- Every PR runs the quick set (Julia 1; it includes the structure check) and the
  docs build. A PR with any path outside `docs/` that does not end in `.md` also
  runs the full suite on Julia 1.10 (LTS) and 1.13. A PR is mergeable only when
  its own `Full suite`, `Quick tests`, docs `build` and any reported Codecov
  statuses are green; a green `main` or nightly run does not count (see
  `test/README.md`, CI and merging).

## Detailed References

- Quick start: `docs/src/getting_started/quickstart.md`
- Architecture: `docs/src/concepts/architecture.md`
- Grid and data conventions: `docs/src/concepts/grids.md`,
  `docs/src/preprocessing/conventions.md`, `docs/src/config/data_sources.md`
- Advection details: `docs/src/theory/advection_schemes.md`
- Preprocessing and binary formats: `docs/src/preprocessing/overview.md`,
  `docs/src/concepts/binary_format.md`
- TM5/GCHP mappings: `docs/src/for_tm5_gchp_users/`
- Code structure, migration rows and the code map: `docs/src/development/structure.md`,
  `docs/src/development/code_map.md`
- Test tiers, the adjoint bitwise harness and CI policy: `test/README.md`
- How Julia is written here (dispatch, kernels, single precision, docstrings, tests):
  the project skill `.agents/skills/atmostransport-julia/` (start with `SKILL.md`)
- Historical design and debugging records: `docs/memos/`, `docs/resources/`
