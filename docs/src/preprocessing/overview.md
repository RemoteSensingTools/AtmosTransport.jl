# [Preprocessing overview](@id Preprocessing-overview)

The preprocessor turns **raw meteorological input** (ERA5 spectral GRIB,
ERA5 N320 native GRIB, GEOS-IT / GEOS-FP native NetCDF, MERRA-2 NetCDF) into
the **transport binary**
(`format_version = 4`) the runtime consumes. It runs offline, once per
day per (source, target) combination; the runtime then memory-maps the
result.

!!! tip "Preprocessing is the expensive stage"
    Spectral synthesis, vertical transforms, regridding, mass balancing, and
    replay verification happen once before a run. Runtime then reads a flat,
    self-describing file with fixed-stride windows. Measure a representative
    day on the intended storage and thread count before estimating a campaign.

## The unified driver and its dispatch axes

Each meteorological (source, target) pair is implemented by a
`process_day(date, grid, settings, vertical; ...)` method; regridding an
existing lat-lon binary to the cubed sphere is the separate entry point
`regrid_transport_binary` / `regrid_ll_binary_to_cs`. The ERA5 spectral
paths (LL, RG, CS) and the GEOS native CS path run through one shared driver,
`run_unified_preprocessor_day!` in
`src/Preprocessing/TransportBinary/driver.jl`. The ERA5 N320 → CS
(`era5_n320_regrid.jl`), MERRA-2 → CS (`merra2_latlon_regrid.jl`), and
LL-binary → CS (`cubed_sphere_regrid.jl`) paths run their own per-day loops
and call the same CS write-time replay and positivity gates.

The unified driver dispatches on three orthogonal axes, each a typed
abstraction:

| Axis | Abstract type | Concrete examples |
| --- | --- | --- |
| **Source** | `AbstractMetReader` | `GEOSNativeReader`; spectral workspaces read GRIB directly |
| **Vertical transform** | `AbstractVerticalTransform` | `IdentityVertical`, `MergeAbovePressure`, `MergeLayersThinnerThan`, `LevelSelection` |
| **Target topology** | `AbstractTargetGeometry` | `LatLonTargetGeometry`, `ReducedGaussianTargetGeometry`, `CubedSphereTargetGeometry` |

The driver pairs each concrete source / vertical / target combination
with a typed contract surface from
`src/Preprocessing/TransportBinary/window_contracts.jl`:

| Trait | Role |
| --- | --- |
| `AbstractWindowContract{G, FT}` | Per-window mass-balance + positivity verification |
| `AbstractWindowWorkspace{G, FT}` | Pre-allocated scratch for the topology |
| `AbstractBinaryWriter{G, FT, Basis}` | On-disk schema for that target + basis |
| `PreprocessorRunCache` | Run-level cache for regridders, compressed Laplacians, etc. |

The `G` type parameter pins topology at compile time; the `Basis` parameter
pins the writer's on-disk label to the runtime's mass basis. Constructor and
writer validations reject incompatible combinations before promotion.

Contracts use `verify_window!`, `update_accumulator!`, and `summarize_status!`;
policy values are fields of the concrete contract. LL balancing takes the
per-window substep schedule and its policy, including for fixed schedules,
and daily output uses the atomic writer lifecycle. LL and RG staging
divergence closures require `B_ifc` with exactly `Nz + 1` coefficients;
missing or mismatched coefficients raise an error.

```mermaid
flowchart LR
    RAW[Raw meteo<br/>GRIB / NetCDF]
    READER[AbstractMetReader<br/>ingest_window!]
    VT[AbstractVerticalTransform<br/>apply_vertical!]
    DRIVER[run_unified_preprocessor_day!]
    BAL[Mass-fix +<br/>Poisson / column balance]
    GATE[Write-time<br/>replay gate + positivity gate]
    WRITER[AbstractBinaryWriter]
    BIN[transport binary]
    RAW --> READER --> VT --> DRIVER --> BAL --> GATE --> WRITER --> BIN
```

### Supported (source × target) combinations

| Source ↓  Target → | LatLon | Reduced Gaussian | CubedSphere |
| --- | --- | --- | --- |
| **Spectral ERA5** | ✅ unified driver | ✅ unified driver | ✅ unified driver |
| **GEOS-IT native** | — | — | ✅ unified driver (production) |
| **GEOS-FP native** | — | — | ✅ unified driver |
| **ERA5 N320 native GRIB** | — | — | ✅ dedicated per-day loop; optional TM5 convection, surface PBL, and TM5 `dkg` sections |
| **MERRA-2 native LL winds** | — | — | 🟡 wind-derived CS writer; convection/PBL fields from the GEOS-Chem archive; files staged externally |
| **LL transport binary → CS** (regrid passthrough) | — | — | 🟡 `regrid_ll_binary_to_cs` (functional; not yet on the unified driver) |

The source-target implementations share the typed preprocessing contract.
The ERA5 N320 and MERRA-2 paths use dedicated wind-derived CS writers run
through the canonical CLI; the MERRA-2 unified OPeNDAP download execution is
not yet wired. `regrid_ll_binary_to_cs` owns its own loop and is run with
`scripts/preprocessing/regrid_ll_transport_binary_to_cs.jl`.

## Run from the CLI

The canonical entry point:

```bash
julia --project=. -t8 scripts/preprocessing/preprocess_transport_binary.jl \
    <preprocessing-config.toml> --day 2021-12-01

# Or a date range:
julia --project=. -t8 scripts/preprocessing/preprocess_transport_binary.jl \
    <preprocessing-config.toml> --start 2021-12-01 --end 2021-12-03
```

The CLI accepts:

- **`--day YYYY-MM-DD`** on every source path.
- **`--start YYYY-MM-DD --end YYYY-MM-DD`** on every source path; the
  spectral path keeps only days for which spectral input is on disk.

If neither flag is given, the spectral path processes every day for which
spectral input is on disk, and native-source paths use
`[input].start_date` / `[input].end_date` from the TOML (and error without
them).

`-t8` enables 8 Julia threads — the spectral synthesis path
parallelizes naturally per latitude row, so threads pay off. The
script reads the TOML, picks the source / vertical / target based on
the configuration, and dispatches into the matching `process_day` method.

## What a preprocessing config contains

This spectral ERA5 example follows
`config/preprocessing/era5_ll72x37_advresln_dec2021_f32.toml`. Native-source
configs use a different vertical-selection interface, described below:

```toml
# Where the raw met data lives
[input]
spectral_dir = "~/data/AtmosTransport/met/era5/0.5x0.5/spectral_hourly"
thermo_dir   = "~/data/AtmosTransport/met/era5/0.5x0.5/physics"
coefficients = "config/era5_L137_coefficients.toml"

# Where the output binary goes + on what basis
[output]
directory  = "~/data/AtmosTransport/met/era5/ll72x37_advresln/transport_binary_dec2021_f32"
mass_basis = "dry"          # binary header: mass_basis = :dry

# Target topology (drives the target axis)
[grid]
type = "latlon"             # "latlon" | "reduced_gaussian" | "cubed_sphere"
nlon = 72
nlat = 37

# The spectral ERA5 path selects/merges levels in [grid].
level_top = 1
level_bot = 137
echlevs = "ml137_tropo34"
merge_min_thickness_Pa = 1000.0

# Numerics
[numerics]
float_type        = "Float32"        # binary's on_disk_float_type
dt                = 900.0            # advection sub-step (s)
met_interval      = 3600.0           # window cadence (s); 1 h for ERA5/GEOS-IT
substep_schedule  = "adaptive_cfl"   # "constant" | "adaptive_cfl"
substep_cfl_target = 0.95            # palindrome-budget CFL target
min_steps_per_window = 2
max_steps_per_window = 16
# write_replay_check = false         # diagnostic only: skip the write-time replay gate

# Optional: pin global-mean dry surface pressure (recommended for ERA5)
[mass_fix]
enable                = true
qv_global_climatology = 0.00247
```

Every source uses the 98,325 Pa target in
`Parameters.GLOBAL_MEAN_DRY_SURFACE_PRESSURE`; it is recorded in the binary
header as `mass_fix_target_ps_dry_pa`.

Native ERA5 can reuse the named L137 interface-selection presets:

```toml
[vertical]
coefficients_file = "config/era5_L137_coefficients.toml"
transform = "level_selection"
preset = "ml137_66L"
```

The N320 reader still synthesizes all 137 native levels. The transform is
applied on the target grid: layer mass and horizontal mass fluxes are summed
over each group, while thermodynamic fields are pressure-mass weighted.

For GEOS-native preprocessing, use `[source] toml = "config/met_sources/geosit.toml"`
and `root_dir` instead of the spectral `[input]` block. That path reads a
`[vertical]` table (`transform`, `threshold_pa`, `coefficients`); do not copy
those keys into a spectral configuration and expect the same selection. See
[GEOS native cubed-sphere](geos_native_cs.md) for the full schema.

## What the unified driver does, conceptually

The ERA5 N320, MERRA-2, and LL-binary regrid loops follow the same
read → balance → `cm` → gate → write sequence inline. For every date in the
requested range, the unified driver runs:

1. **Build the run-level cache** (`PreprocessorRunCache`) — once per
   run, not once per day. The LL→CS regridder and the RG compressed
   Laplacian both live here.
2. **Allocate the topology workspace** (`allocate_window_workspace`) —
   one instance per day; reused across all 24 windows.
3. **Open the day's source readers** — spectral workspaces read GRIB, while `GEOSNativeReader` opens hourly NetCDF.
4. **Per window** (typically 24 hourly windows per day):
    - **`ingest_window!`** — read the source data into the workspace's
      raw buffers. For chained sources (`GEOSNativeReader`) the
      previous window's endpoint feeds into the current window's seed.
    - **`apply_vertical!`** — fold raw vertical fields through the
      configured `AbstractVerticalTransform`.
    - **`drain_ready_windows!`** — once enough source windows are
      ready, balance horizontal fluxes (spectral: Poisson; GEOS-native:
      column balance against the raw next-hour dry endpoint), then
      diagnose `cm` from the balanced fluxes and the explicit `dm`.
    - **`verify_window!`** — write-time replay gate
      (`‖m_evolved − m_stored_{n+1}‖ / ‖m_stored_{n+1}‖ ≤ tol`) plus
      per-substep positivity gate
      (`2·(out_x + out_y + out_z) / m_start < safety`). Failures abort
      the run rather than producing a known-bad file.
    - **`write_window!`** — stream the window to the binary.
5. **`flush_final_windows!`** — handle the last window's closure
   (next-day hour-0 endpoint or zero-tendency fallback) and patch the
   header (`steps_per_window_by_window`, `poisson_balance_target_scale_by_window`).
6. **Cross-day chaining** — the day's final mass endpoint is threaded
   into the next day's seed so window boundaries close.

## Where to read next

- [ERA5 spectral path](spectral_era5.md) — the LL / RG / CS spectral pipeline
  (Holton synthesis, vertical merging, mass-fix, Poisson balance).
- [GEOS native cubed-sphere](geos_native_cs.md) — the GEOS-IT / GEOS-FP CS
  passthrough (column balance + raw dry endpoint, dry-basis conversion,
  GCHP convection + VDIFF wiring, adaptive substep schedule).
- [Regridding](regridding.md) — conservative weights, `IdentityRegrid`,
  extensive/intensive contract.
- [Conventions cheat sheet](conventions.md) — units, replay tolerances,
  level orientation, panel conventions — the one-page reference for
  debugging an unexpected binary.

The first pipeline stages live in `Preprocessing.Common`, `Preprocessing.Vertical`
and `Preprocessing.Spectral`. Common supplies contracts; Vertical depends on
Common, and Spectral depends on Common and Vertical. Scripts keep using the
`Preprocessing` facade. Target implementations live in
`Preprocessing.LatLonTarget`, `Preprocessing.ReducedGaussianTarget` and
`Preprocessing.CubedSphereTarget`; their existing source folders are retained.
The erroring typed pressure-overlap stub, unused
spectral reader placeholder and test-only seed accessors are removed; spectral
pressure-overlap remapping and day chaining retain their production paths.

Native sources are independent `Preprocessing.GEOS`, `.ERA5` and `.MERRA2`
submodules under `src/Preprocessing/Sources/`. They use lower stage and target
APIs directly; the root owns configuration dispatch and the public facade.

## Optional sweep-based step selection

For split PPM, you can prepare a second set of cubed-sphere files from
existing dry, window-constant binaries with explicit mass changes and
substep amounts. The original files remain unchanged. Use an empty output
directory and keep the same filename pattern for the run.

```bash
julia -t 8 --project=. scripts/preprocessing/reschedule_cs_binary.jl \
    config/preprocessing/sweep_courant.toml met/sweep met/original/*.bin
```

The equivalent Julia call for one file is

```julia
using AtmosTransport.Preprocessing
reschedule_cs_binary(input_path, output_path, SweepCourant(0.95))
```

The default `CombinedCourant()` checks the combined budget and keeps the
original counts. The example TOML selects `criterion = "sweep"`. Its `limit`
is the maximum dry-air fraction a sweep may export, up to 0.95. A smaller
limit generally takes more steps. See [the Courant calculation](../theory/advection_schemes.md).

Point the forward run’s `[input].folder` at the output.
Use `[advection].scheme = "ppm"`, the file's floating-point precision and
a window air reset. Leave `check_binary_cfl` off. That optional check uses
the original combined budget. The revised files carry a distinct
`split_sweep_schedule` contract so older readers reject them. The file
contains all time steps and scaled face transfers needed for replay.
The original wind and closure certificates are retained as source metadata.
The conversion checks dry-air continuity against each window’s stored mass
change and verifies the sweep budgets. Publication uses a hard link in the
output directory so a concurrent writer cannot replace a completed file.

For the split PPM adjoint use the monotone or CW84 horizontal limiter with
the default vertical scheme or either FV3 profile. Capture the simulation
with `cs_adjoint_inputs` so replay uses its exact step counts and reset
targets. The adjoint holds the meteorology and counts fixed. The existing
restrictions on other operators, including radioactive decay, still apply.
