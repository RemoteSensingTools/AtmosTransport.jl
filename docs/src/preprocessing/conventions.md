# Conventions cheat sheet

The single-page reference for unit conventions, hard-coded constants,
auto-detected formats, and replay tolerances. Useful when you're
debugging an unexpected binary header or trying to consume an
external dataset that doesn't quite match the runtime contract.

## `mass_flux_dt = 450 s` — the FV3 dynamics step

GEOS / FV3 native `MFXC` and `MFYC` are accumulated over the
**dynamics timestep** (default 450 s for GEOS-IT C180), not the
1-hour met window. Treating them as per-second rates without dividing
by `mass_flux_dt` makes transport ~8× too slow.

| Where | What |
|---|---|
| `[preprocessing] mass_flux_dt_seconds` (source-descriptor TOML, e.g. `config/met_sources/geosit.toml`) | The scalar a user must set. Defaults to `450.0`. |
| `src/Preprocessing/Sources/GEOS/geos_read_window.jl::read_window!` | Where the division happens (`am ∝ MFXC / mass_flux_dt`); the GEOS-CS orchestrator then converts the per-second rate to the binary's `flux_kind = :substep_mass_amount` units before write. |
| `state.air_mass` after one window | Should remain `O(1)` relative to its starting value; an `O(8)` jump means the constant got missed. |

Spectral preprocessing does not have an equivalent constant — Holton
synthesis already produces per-second rates.

## Dry-basis conversion

`DELP_dry = DELP_moist · (1 − qv)` is applied at the cell-center
level; for face-staggered fluxes the dry factor is the average of
the two adjacent cell-center `(1 − qv)` values.

| Path | Function | Where |
|---|---|---|
| Spectral ERA5 (LL/RG/CS) | `apply_dry_basis_native!` | `src/Preprocessing/Spectral/mass_support.jl` — runs after spectral synthesis, before binary write. |
| GEOS native CS, mass | `endpoint_dry_mass!` (centers) | `src/Preprocessing/Sources/GEOS/geos_panels.jl` — runs at endpoint reconstruction. |
| GEOS native CS, `MFXC`/`MFYC` | `cs_total_air_fluxes_to_dry!` (face rule `flux_face_humidity`) | `src/Preprocessing/MassClosure/cs_native_fluxes.jl` — called by `read_window!` at native resolution, before staggering, coarsening and balance. |
| GEOS convection forcing (cmfmc / dtrain) | `moist_to_dry_cmfmc!`, `moist_to_dry_dtrain!` | `src/Preprocessing/Sources/GEOS/geos_read_window.jl` — runs in the convection-read block. |

`MFXC` / `MFYC` from GEOS are **total-air** fluxes like `DELP`: the FV3
dycore advects its total-air `delp` and GEOS exports the accumulated flux
without a humidity factor. GCHP's standard (MAPL2)
`GCHPctmEnv_GridCompMod.F90` multiplies them by `(1 − SPHU0)` since 14.8.1
(PR #577), under `CORRECT_MASS_FLUX_FOR_HUMIDITY` (default 1); the 14.8.1
MAPL3 file `GCHPctmEnv_GridCompMod.mapl3.F90` still divides (lines 375–379,
switch default `.false.`). Before 2026-12-19 the reader treated them as
already dry. Their face humidity is the window mean of the two endpoints,
averaged over the two cells that share the face (`"centered"`, default) or
taken from the cell that stores the flux (`"gchp_cell"`, GCHP's spatial rule).

"Dry" here means **vapour-free** air. FV3 `delp` carries all water species
(`init_hydro.F90:296-300`), but `DELP · (1 − qv)` and `F · (1 − q̂)` remove
water vapour only, as GCHP does, so the condensate stays in. Its share of the
air mass was not measured; 1e-5 to 1e-4 is an order-of-magnitude estimate,
not read from the source and not checked against data (see the developer
note `docs/resources/developer_notes/GEOS_NATIVE_MASS_FLUX_CONVENTION_2026-12-19.md`).

## GEOS `MFXC` / `MFYC` staggering

FV3 stores `MFXC[i, j]` on the **west** face of cell `(i, j)` and
`MFYC[i, j]` on its **south** face, positive towards `+i` / `+j`; a panel's
east and north edge faces are the west or south faces of the neighbouring
panel (`geos_native_to_face_flux!`). Binaries written before 2026-12-19 put
them on the east/north faces, one cell off; they lack the header key
`geos_mass_flux_convention`, opening them fails, and they must be
regenerated. Evidence and measurements: the developer note
`docs/resources/developer_notes/GEOS_NATIVE_MASS_FLUX_CONVENTION_2026-12-19.md`.

## Level orientation

GEOS-IT files are **bottom-up** (level index 1 is the surface, level
index `Nz` is the top of the model). The runtime expects **top-down**
(level 1 = TOA, level `Nz` = surface). The reader auto-detects and
flips once at read time.

```julia
src/Preprocessing/Sources/GEOS/geos_native_files.jl::detect_level_orientation(ctm_a1)
    -> :bottom_up | :top_down
```

The heuristic compares `mean(DELP[:, :, :, 1, 1])` against
`mean(DELP[:, :, :, Nz, 1])` — the surface DELP is `O(1000 Pa)` and
the TOA DELP is `O(1 Pa)`, so the ordering is unambiguous.

NetCDF `lev:positive` attributes are not consulted in the current GEOS reader;
level orientation comes from the DELP-magnitude heuristic above. A non-GMAO
source for which that heuristic is invalid needs a dedicated reader method
instead of relying on this path.

ERA5 spectral output is already top-down; no flip needed.

## Panel conventions (cubed-sphere only)

| Convention | Symbol | Equatorial panels | North | South |
|---|---|---|---|---|
| Gnomonic | `:gnomonic` | 1, 2, 3, 4 | 5 | 6 |
| GEOS-native | `:geos_native` | 1, 2, 4, 5 | 3 | 6 |

The preprocessor writes the active convention into the binary header
as `panel_convention`. The runtime reads it back and constructs the
matching `PanelConnectivity` (panel-edge wiring used to rotate fluxes
across panel boundaries). **Picking the wrong convention silently
produces panel-edge artifacts** — every diagnostic tool emits the
panel layout schematic so this is easy to verify visually; see the
[Cubed-sphere section of the Grids page](@ref Grids) for the side-by-side
schematic.

## Units in the binary payload

| Section | Unit | Basis | Layout |
|---|---|---|---|
| `:m`        | **kg per cell** | matches `mass_basis` header | `(Nx, Ny, Nz)` LL / `(ncells, Nz)` RG / `NTuple{6, (Nc, Nc, Nz)}` CS |
| `:am`       | **kg per substep** (`flux_kind = :substep_mass_amount`; the per-window total is `2 × steps_per_window` times the stored value) | matches header | LL: `(Nx+1, Ny, Nz)`; CS: `(Nc+1, Nc, Nz)` per panel (canonical + halo) |
| `:bm`       | **kg per substep** | matches header | LL: `(Nx, Ny+1, Nz)`; CS: `(Nc, Nc+1, Nz)` per panel |
| `:hflux`    | **kg per substep** | matches header | RG only — face-indexed `(nface_h, Nz)` |
| `:cm`       | **kg per substep** | matches header | extends `Nz` by 1 along the vertical axis |
| `:ps`       | Pa | dry if `mass_basis = :dry` | `(Nx, Ny)` LL etc. |
| `:dm`       | **kg per cell** | matches header | per-window mass tendency for the explicit-`dm` replay closure |
| `:qv_start`/`:qv_end` | kg / kg | (water-mass mixing ratio is basis-agnostic) | optional endpoint pair — set when `[output] include_qv = true` |
| `:cmfmc`    | kg / m² / s | dry-converted by the GEOS reader | NZ+1 interfaces |
| `:dtrain`   | kg / m² / s | dry-converted by the GEOS reader | NZ centers |
| `:entu`, `:detu`, `:entd`, `:detd` | kg / m² / s | matches `tm5_convection_mass_basis` and the binary `mass_basis`; ERA5/TM5 moist source fluxes are converted during preprocessing | NZ centers, all four required together for `TM5Convection` and `IFSConvection` |
| `:pblh`, `:ustar`, `:pbl_hflux`, `:t2m` | SI surface quantities | basis-agnostic | per-cell surface fields; all four together feed `WindowPBLKzField` |
| `:vdiff_u`, `:vdiff_v`, `:vdiff_t`, `:vdiff_qv` | m/s, K, kg/kg at substep cadence | dry where applicable | NZ centers, feeds `LocalHoltslagBovilleKzField` |

Maintained writers that include the four TM5 sections set
`tm5_convection_mass_basis` to the same value as `mass_basis`. A dry TM5
binary without that key predates the ERA5 moist-to-dry conversion: readers
currently warn so the frozen production archive remains usable, and will
reject such binaries after that archive is regenerated.

TM5 sections record where they come from. The ERA5 N320 writer sets
`tm5_convection_source = "ec2tm_from_rates(udmf,ddmf,udrf,ddrf)"` and
`tm5_ec2tm_convention = "tm5_halflevel_v3"`: ERA5 UDMF/DDMF level `k` is the
flux through the top of layer `k`, nothing crosses the ground, the cloud
top is the layer above the first interface with flux, and the downdraft
detrainment archived on level `k` is that of layer `k - 1` (see
[ERA5 → TM5 fields](@ref tm5-ec2tm)). The CATRINE attachment records
`convection_attachment`. On opening, readers reject ERA5-derived sections
without the current convention (built before issue #54, or with TM5's
same-layer downdraft detrainment, `"tm5_halflevel_v2"`), lat-lon binaries
with TM5 sections from the ERA5 spectral preprocessor (the retired
physics-file route, issue #55), and lat-lon → cubed-sphere regrids of those;
each error asks for regeneration. Sections without a recorded source are
accepted.

The CATRINE attachment can also put the ERA5-based fields on a binary of other
meteorology and other hybrid levels, for example MERRA-2 L72
(`--vertical-mapping pressure_overlap`). For a dry-basis binary the archive
fluxes are first converted to dry air with the ERA5 N320 humidity, the moisture
of the air that the ERA5 fluxes carry, at the start of each transport window;
`--era5-root` names that archive and is required unless the binary is itself
ERA5-derived (a moist binary needs no humidity). The attachment then regrids
the fields horizontally at the native ERA5 L137 levels and, on every cube
column, places the ERA5 interfaces `A + B ps` and the binary's interfaces over
the same total surface pressure: the stored `ps` when it is total, otherwise
the dry `ps` converted with the binary's `vdiff_qv` humidity, as the initial
conditions do (a dry `ps` without `vdiff_qv` is rejected). Each ERA5 layer
total is distributed over the target layers in proportion to the pressure
overlap. Column sums are preserved; ERA5 pressure above the target top goes to
the top layer. Every section of the input binary is kept, so `cmfmc`
convection and the GEOS boundary-layer scheme still run on the output, and so
is every header key of the input that the output does not set itself. Inputs
of format version 5 or with Float64 sections are rejected. The header records
`convection_attachment = "legacy_catrine_1deg_3hour_tm5_to_cs_pressure_overlap_v1"`,
`convection_meteorology`, `convection_host_meteorology` (the input's
`source_type`, else its `preprocessor`), `host_git_commit` and
`convection_vertical_mapping`: such a binary is a sensitivity-experiment
product, not a consistent one.

The transport-binary core fields (`:m`, `:am`, `:bm`, `:cm`, `:dm`)
are stored as **per-cell mass** and **per-substep mass amount**
(`flux_kind = :substep_mass_amount`), not per-area / per-second
fluxes. The runtime advection step consumes them directly without
unit conversion. Convection forcing arrays (`:cmfmc`, `:dtrain`,
`:entu`, …) come from external met physics and stay in their
native per-area-per-second units; the operator handles the
multiplication by `dt` at apply time.

!!! note "Current format only"
    Maintained writers emit transport-binary version 4, or version 5 when
    they record a flux-construction identity; maintained readers accept
    versions 4 and 5 and reject every other format. Use `inspect_binary` to
    verify data rather than inferring a format from a directory name.

## Replay tolerances

The replay check tests every cell's window budget,
`|m_evolved − m_next| ≤ τ (|m_cur| + |m_next| + 2 n Σ_faces |F|)` with `n`
substeps per window (see `verify_window_continuity`):

| FT | `replay_tolerance(FT)` | worst current binary |
|---|---|---|
| `Float64` | `1e-12` (`REPLAY_TOLERANCE_FLOAT64`) | `6.5e-14` |
| `Float32` | `1e-5` (`REPLAY_TOLERANCE_FLOAT32`) | `1.0e-6` |

The values are defined in `src/Parameters/NumericalDefaults.jl`;
`replay_tolerance` is in `src/MetDrivers/ReplayContinuity.jl`. Used by:

- **Write-time gate** in every preprocessing path
  (`verify_window!` with the topology contract; CS also uses
  `verify_cs_window_contract!`).
  Failures abort the run.
- **Opt-in load-time gate** at runtime. Enable with `[input]
  validate_replay = true`, or by constructing the driver with
  `validate_replay = true`. Failures throw an `ArgumentError` pointing at
  the worst-cell location.

The two tolerances follow the measured noise floors. Float64 binaries are
limited by the residual of the Poisson flux balance (at most `6.5e-14` in
the 2026-10 goldens); Float32 binaries by Float32 rounding (at most
`1.0e-6`, about 9 `eps(Float32)`, in C90 and C180 binaries from ERA5,
MERRA-2 and GEOS-IT). Because the residual is measured
against each cell's own budget, the test is as strict in thin top-level
cells as in thick ones.

## Per-source data layout cheat sheet

### ERA5 spectral

```
~/data/AtmosTransport/met/era5/
└── 0.5x0.5/
    ├── spectral_hourly/
    │   ├── era5_spectral_YYYYMMDD_lnsp.gb     # log surface pressure
    │   └── era5_spectral_YYYYMMDD_vo_d.gb     # vorticity + divergence
    └── physics/
        └── era5_thermo_ml_YYYYMMDD.nc          # specific humidity
```

### ERA5 N320 native GRIB

Vorticity, divergence, temperature and `lnsp` are spectral and are synthesized
at the `ReducedGaussianMesh` cell centres, `(i − ½) Δλ` in each ring. Specific
humidity and the convective mass fluxes are `reduced_gg` grid points whose
first point is at 0°, so point `i` sits at `(i − 1) Δλ`; the reader
interpolates them to the cell centres (`_reorder_grib_reduced_gg_to_mesh!`)
and rejects files whose first point is elsewhere.

### GEOS-IT C180 native

```
~/data/AtmosTransport/met/geosit/C180/native/
├── GEOSIT.YYYYMMDD.CTM_A1.C180.nc              # MFXC, MFYC, DELP (hourly)
├── GEOSIT.YYYYMMDD.CTM_I1.C180.nc              # PS, QV (hourly instantaneous)
├── GEOSIT.YYYYMMDD.A3mstE.C180.nc              # CMFMC (3-hourly)  — convection
└── GEOSIT.YYYYMMDD.A3dyn.C180.nc               # DTRAIN (3-hourly) — convection
```

The day after the requested range is also required (for the last
window's forward-flux endpoints).

## v4 header fields (preprocessor-set)

| Field | Required? | Notes |
| --- | --- | --- |
| `format_version` | yes | Must be `4` — every other version is rejected. |
| `steps_per_window_by_window :: Vector{Int}` | yes | Length `nwindow`. Per-window adaptive substep count (GEOS-CS) or constant (spectral). |
| `poisson_balance_target_scale_by_window :: Vector{Float64}` | yes | Length `nwindow`. Scale factor used by the per-window balance step. |
| `time_step_schedule` | yes | `"constant"` if all entries of `steps_per_window_by_window` are equal, else `"per_window"`. |
| `runtime_substep_contract` | optional | `"binary_schedule"` (CS only) — tells the runtime to advance using the per-window schedule. |
| `geos_mass_flux_convention` | yes (CS GEOS only) | `"fv3_west_south_total_air_to_dry_v1"`: `MFXC`/`MFYC` read on the FV3 west/south faces and converted from total to dry air. Opening a GEOS native binary (marked by `geos_cs_resolution_strategy`) without this value fails. |
| `geos_mass_flux_face_humidity` | optional (CS GEOS only) | Face-humidity rule of that conversion, `"centered"` or `"gchp_cell"`. |
| `geos_mass_endpoint` | optional (CS GEOS only) | `"raw_dry_endpoint"` — records that the mass target is the raw GEOS dry endpoint, not the pressure-fixer endpoint. |
| `ps_offsets_pa_per_window` | optional (LL spectral only) | Per-window PS offsets applied by `pin_global_mean_ps!`. |
| `preprocessor_contract` | optional (CS only) | Free-form tag, e.g. `"plan41_variable_substeps"`. |

## What's next

- [Inspecting output](../getting_started/inspecting_output.md) — verify a freshly-built binary.
- [Concepts: binary format](../concepts/binary_format.md) — the full
  header schema and capability surface.
