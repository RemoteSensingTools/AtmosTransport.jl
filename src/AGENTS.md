# src/ - Agent Instructions

Adds to the root `AGENTS.md`; the deeper `AGENTS.md` files under `src/` add to this one.

## Layering, structure check and code map

- Top-level include order follows `src/AtmosTransport.jl`:
  `ConfigChecks -> Architectures -> SectionTimer -> LogLevels -> AtomicFiles ->`
  `Quantities -> Parameters -> Grids -> State -> Output -> Observations ->`
  `MetDrivers -> Operators -> Tape -> Adjoints -> Regridding -> GriddedIO ->`
  `Preprocessing -> Models -> Diagnostics -> Extras`.
- Later modules may depend on earlier ones, never the reverse.
  `scripts/checks/check_structure.jl` (run with `--project=test`) enforces this
  against `src/LAYERS.toml`; a PR that moves, renames or splits a folder, module
  or source file declares it as rows in `test/structure/migrations.toml` and
  regenerates the code map (`--write-code-map`). See
  `docs/src/development/structure.md`.
- Any change to a `.jl` file under `src/` or `ext/`, comments included, or to a
  `# shared:` line of a README also needs the regenerated code map:
  `julia --startup-file=no --project=test scripts/checks/check_structure.jl --write-code-map`.
  `test/core/test_structure.jl` compares `docs/src/development/code_map.md` byte for byte.
- Submodule order of `Models`: `Physics -> Core -> InitialConditionIO -> Runner`.
- `src/Extras` (Visualization, Analysis, Downloads) is non-core: no tests,
  excluded from coverage.
- Each `src/` folder has a `README.md` (purpose, file map, Depends on, Used by,
  Shared helpers owned here, Forward<->adjoint mirrors; `Extras/Downloads/sources/`
  is covered by its parent's); read it before editing the folder. A `.jl` file
  added, renamed or removed changes its file map (`test/core/test_readme_current.jl`).

## Cross-cutting physical contracts

These bind every folder under `src/`: preprocessing writes them, `MetDrivers`
replays them, and the operators, adjoints and tape rely on them.

- Model levels run top (k = 1) to surface (k = Nz); `cm[k]` is the air-mass
  flux through the top interface of layer k, positive downward
  (`cm[1] = cm[Nz+1] = 0`).
- Transport binaries are dry-basis by default; preprocessing is responsible for
  carrier-mass conversion and continuity closure.
- Transport binaries must satisfy explicit-`dm` `cm` closure at write time. If
  replay or continuity checks fail, regenerate the binary. `cm` is diagnosed
  from the explicit per-layer air-mass change to the next window
  (`m_next − m_cur`, per flux application), integrated from `cm[1] = 0`, not
  from the hybrid `Δb·Σdm` form, so each cell's replay
  `m_cur − 2n(div_h + cm[k+1] − cm[k]) = m_next` closes to round-off
  (`MetDrivers.recompute_cm_from_dm_target!`, on the cubed sphere
  `diagnose_cs_cm!`; `verify_window_continuity`).
- Cubed-sphere code uses the GEOS file panel convention. Panel connectivity and
  edge orientation live in `src/Grids/PanelConnectivity.jl`.
- Adjoint and tape changes that are not meant to change gradients keep them
  bitwise identical on CPU (Float64 and Float32, one thread):
  `test/core/test_cs_adjoint_tape_bitwise.jl` runs
  `test/helpers/cs_adjoint_tape_harness.jl`; its committed digests are checked
  only on the reference host, so elsewhere A/B with `--record` on main and
  `--check` on the branch (see `test/README.md`). GPU gradients can differ in
  the last bits run to run (atomic adds), so bitwise checks run on CPU. This
  applies to any adjoint kernel or tape change (`*adjoint*` files under
  `src/Operators`, `src/Models`, `src/Adjoints`, `src/Tape`).
- Forward and adjoint stay mirrors: if a folder README lists a mirror for a
  file, change both or state why not; a new operator declares its adjoint
  support or refusal.

## Code rules

- Physical constants live in `src/Parameters/PhysicalConstants.jl`; import
  them by name instead of writing literals.
- Imports between package modules are relative (`..X`, `...Preprocessing.Y`);
  never `using`/`import AtmosTransport.X` inside `src/` (tests that load a
  sandboxed copy of the package would bind the real one). Do not give a new
  module the name of a Base/Core/stdlib module or a package dependency: JET 0.9
  resolves a relative `..Core` to Julia's built-in `Core`. The one existing
  exception, `Models.Core`, is always imported by its full relative path
  (`...Models.Core`); inside `Models`, Julia's own module is `Base.Core`.
  `test/core/test_undefined_names.jl` catches names lost when code moves
  between modules.
- Do not add `Real -> FT` outer constructors unless there is a real ambiguity;
  Julia already converts through synthesized constructors.
- Parametric kwarg defaults like `Foo{FT}()` inside a `where FT` signature fail
  at module scope. Use `nothing` and construct inside the function body.
- For GPU-aware structs, keep array fields parametric and dispatch on
  `parent(arr)` or `KernelAbstractions.get_backend(arr)`, not `arr isa Array`.
- `GriddedIO` owns the conventions of native gridded input files (coordinate
  names, fill policy, lat-lon orientation, source meshes, time decoding, flux
  units, `cs_native` and lat-lon flux-file schemas); initial-condition and
  surface-flux loaders read files through it, never with private helpers.
- New met driver: subtype `AbstractMetDriver`, implement the required
  window/time methods in `src/MetDrivers/AbstractMetDriver.jl`, and add a
  source mapping in `config/met_sources/`.

More in [`src/README.md`](README.md) and in each folder's `README.md`.
