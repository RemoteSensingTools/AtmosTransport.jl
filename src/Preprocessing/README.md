# Preprocessing

Offline generation of transport binaries from meteorological input.

ERA5 spectral or N320 GRIB, GEOS-IT/GEOS-FP cubed-sphere NetCDF, and MERRA-2
lat-lon NetCDF become one binary per day on a lat-lon, reduced-Gaussian, or
cubed-sphere target: a JSON header plus, per met window, `m`, `am`/`bm` (RG:
face-indexed `hflux`), `cm`, `ps`, forward deltas (CS `dm`; LL `dam`, `dbm`,
`dcm`, `dm`; none on RG), and optional physics sections. By default every
writer balances the fluxes, diagnoses `cm`, and runs the replay and positivity
gates before the file is kept (exceptions under Invariants). The runtime reads it through [`../MetDrivers/`](../MetDrivers/README.md).

Every output target is built on `Parameters.EARTH_RADIUS` (6 371 000 m), and
that value is written as `planet_radius_m` so preprocessing areas and runtime
areas are identical. `IFS_EARTH_RADIUS` (6 371 229 m) is source-side only:
ERA5 spectral transforms, the native N320 source sphere, and the TM5 humidity
remap retain it where reproducing IFS geometry requires it.

## Entry Points

- CLI: [`../../scripts/preprocessing/preprocess_transport_binary.jl`](../../scripts/preprocessing/preprocess_transport_binary.jl)
  `<config.toml> [--day D | --start D --end D]` calls
  `process_day(cfg::Dict{String, Any}; day_override, start_date, end_date)` in
  [`entrypoint.jl`](entrypoint.jl). A config
  with `[source].toml` takes the native-source path (`load_met_settings`);
  otherwise it is ERA5 spectral (`[input].spectral_dir`, `ERA5SpectralSettings`).
- Per-day extension point: `process_day(date, grid::AbstractTargetGeometry,
  settings, vertical; ...)`; the fallback in
  [`TransportBinary/topology_dispatch.jl`](TransportBinary/topology_dispatch.jl)
  rejects pairs unless `preprocessor_pair_supported` returns `true`.
- Target grids: `build_target_geometry(cfg_grid, FT)` ([`Core/target_geometry.jl`](Core/target_geometry.jl));
  `[grid].type` is `latlon`, `era5_native_reduced_gaussian` (alias
  `reduced_gaussian`), `synthetic_reduced_gaussian`, or `cubed_sphere`.
- `load_met_settings` ([`Core/source_factory.jl`](Core/source_factory.jl)) and
  `run_unified_preprocessor_day!` ([`TransportBinary/README.md`](TransportBinary/README.md)).
- Other tools with CLIs under [`../../scripts/preprocessing/`](../../scripts/preprocessing/):
  `regrid_transport_binary` / `regrid_ll_binary_to_cs` (LL binary to CS),
  `coarsen_nested_cs_transport_binary` (experimental).
- TM5 convection sections come from the ERA5 N320 to CS path
  (`include_convection = true` in the met source) or from
  the attachment script
  [`../../scripts/preprocessing/attach_catrine_tm5_convection_cs.jl`](../../scripts/preprocessing/attach_catrine_tm5_convection_cs.jl)
  (ERA5-derived binaries through their `merge_map`, or, with
  `--vertical-mapping pressure_overlap`, binaries on other levels such as
  MERRA-2, keeping all their sections). The lat-lon spectral path writes
  none; a config with a `[tm5_convection]` table is rejected
  (`reject_removed_tm5_convection_route`).

## Supported Source and Target Pairs

| Settings type | Target | `process_day` lives in | Day loop |
|---|---|---|---|
| `ERA5SpectralSettings` | `LatLonTargetGeometry` | [`Targets/LatLon/latlon_spectral.jl`](Targets/LatLon/latlon_spectral.jl) | unified driver |
| `ERA5SpectralSettings` | `ReducedGaussianTargetGeometry` | [`Targets/ReducedGaussian/reduced_spectral_day.jl`](Targets/ReducedGaussian/reduced_spectral_day.jl) | unified driver |
| `ERA5SpectralSettings` | `CubedSphereTargetGeometry` | [`Targets/CubedSphere/cubed_sphere_spectral.jl`](Targets/CubedSphere/cubed_sphere_spectral.jl) | unified driver |
| `GEOSITSettings`, `GEOSFPSettings` | `CubedSphereTargetGeometry` | [`Sources/GEOS/cubed_sphere_geos.jl`](Sources/GEOS/cubed_sphere_geos.jl) | unified driver |
| `ERA5N320Settings` | `CubedSphereTargetGeometry` | [`Sources/ERA5/era5_n320_regrid.jl`](Sources/ERA5/era5_n320_regrid.jl) | own loop |
| `MERRA2Settings` | `CubedSphereTargetGeometry` | [`Sources/MERRA2/merra2_latlon_regrid.jl`](Sources/MERRA2/merra2_latlon_regrid.jl) | own loop |
| LL transport binary | `CubedSphereTargetGeometry` | [`Targets/CubedSphere/cubed_sphere_regrid.jl`](Targets/CubedSphere/cubed_sphere_regrid.jl) | own loop, own CLI |

GEOS targets need `panel_convention = "geos_native"` and a target `Nc` equal
to the source `Nc` or an integer divisor of it (nested block coarsening).

## Pipeline

The entry point resolves configuration once and calls `process_day` per date.
Native sources run days serially, passing `final_m` and `global_mass_target_kg`
forward. The driver can thread days only when `supports_day_threading(settings)`,
`chain_mass = false`, and an enabled mass pin has a fixed target; ERA5 N320
currently returns `false` because its inner kernels use static thread schedules.

Default point-sampled ERA5 spectral to LL, RG, or CS:

1. Read the day's VO/D/LNSP GRIB (`read_day_spectral`; missing files skip the
   day with a warning) and next-day 00 UTC when present (`next_day_hour0`).
2. Per hour, synthesize `ps` and winds and build native `m` and fluxes
   (`spectral_to_native_fields!`; CS uses an internal LL staging grid).
3. Pin global dry mass when `[mass_fix].enable` (default `true` here) with
   `pin_global_mean_ps_using_qv!` (hourly qv) or `pin_global_mean_ps!`; convert
   to dry basis; merge to output levels.
4. CS only: conservative regrid to panels and build face fluxes through the
   shared typed construction (`VectorFaceFluxes`, `PanelAverageFluxes`, or
   `LineIntegralFaceFluxes`), averaging raw endpoint fluxes by default.
5. Column-balance against the forward endpoint mass (LL
   `balance_column_mass_fluxes!`, CS `balance_cs_column_mass_fluxes!`, RG
   `balance_compressed_column_fluxes!`; each spreads its face corrections over
   the layers with `spread_column_correction!`), then diagnose `cm`
   (`recompute_cm_from_dm_target!`, `diagnose_cs_cm!`).
6. Choose the substep count, run the window contract, write. LL stores all
   windows and balances them at flush; RG and CS emit window `n` after
   ingesting window `n + 1`.

GEOS-IT / GEOS-FP to CS:

1. `read_window!` fills a `RawWindow`: dry endpoint mass from moist `PS`/`QV`
   (`endpoint_dry_mass!`), total-air `MFXC`/`MFYC` divided by `mass_flux_dt` and
   converted to dry air at native resolution, top-down levels.
   GEOS-FP fallback physics validates its own level order using physical
   `lev` metadata or matching physics I3 QV, then normalizes CMFMC/DTRAIN
   before coordinate-aware interpolation and drying. Cached daily stencils
   preserve the shortened polar intervals and periodic longitude seam.
   OF-119 requires regenerating binaries from `geosfp_c720_native_to_cs720.toml`
   and `geosfp_c720_native_to_cs180.toml` with `latlon_025`; the former reader
   displaced all fallback fields in latitude and inherited CTM order for
   convection (see [details](../../docs/src/preprocessing/geos_native_cs.md)).
2. Stagger fluxes to faces (identity or block coarsening), apply the vertical
   plan, seed `m_cur` (previous endpoint when chaining) and the target from the
   raw dry endpoint, and pin both when `[mass_fix].enable`.
3. Default `geos_cm_closure = "endpoint_balanced"`: `balance_cs_column_mass_fluxes!`,
   then `diagnose_cs_cm!`.
4. Adaptive substeps, contract, write with `flux_kind = :full_window_mass_amount`.

ERA5 N320 and MERRA-2 to CS:

1. Read source fields, regrid PS, winds, and humidity conservatively to CS,
   re-derive dry layer mass there, and pin it when `[mass_fix].enable` and the
   target is finite (`mode = "target_ps_dry"`, the default).
2. Build face fluxes from winds ([`MassClosure/flux_construction.jl`](MassClosure/flux_construction.jl)
   options), merge levels (N320), column-balance, `diagnose_cs_cm!`.
3. Adaptive substeps, `verify_cs_window_contract!`, write, summarize, promote.

## File Map

- [`Preprocessing.jl`](Preprocessing.jl) — module wiring and public facade.
- [`entrypoint.jl`](entrypoint.jl) — TOML/configuration dispatch, date iteration and cross-day carry.
- [Common](Core/README.md), [Vertical](Vertical/README.md), [Spectral](Spectral/README.md),
  [MassClosure](MassClosure/README.md), [PhysicsInputs](PhysicsInputs/README.md) — ordered pipeline stages.
- [TransportBinary](TransportBinary/README.md) — writer, evidence and window protocols.
- [Targets](Targets/README.md) — `LatLonTarget`, `ReducedGaussianTarget` and `CubedSphereTarget` submodules.
- [Sources](Sources/README.md) — independent GEOS, ERA5 and MERRA2 submodules.

## Common Tasks

- Adding a met source: follow [`Core/source_factory.jl`](Core/source_factory.jl). Its
  `process_day` must accept the entry point's full keyword set (end with
  `kwargs...`) and return a NamedTuple; the serial loop reads `final_m` and
  `global_mass_target_kg` from it with `get`.
- Adding a target topology: subtype `AbstractTargetGeometry`, add
  `build_target_geometry(::Val{:kind}, cfg_grid, FT)` and
  `supports_spectral_massflux_preprocessing` (else `ensure_supported_target`
  rejects it), then a contract, writer, and hooks (see `TransportBinary/`).
- Debugging a replay-gate failure ("Write-time replay gate FAILED for ...
  window N"): every cell's residual must stay within `replay_tolerance(FT)`
  (`1e-5` Float32, `1e-12` Float64) of the summed magnitudes of its budget
  terms. Check that `cm` was diagnosed after the last change to the
  horizontal fluxes, that balance and replay use the same `m_next`, and the
  final window's next-day endpoint. `[numerics] write_replay_check = false`
  skips write-time replay on every path; positivity still runs. Inspect
  outputs with [`../../scripts/diagnostics/inspect_transport_binary.jl`](../../scripts/diagnostics/inspect_transport_binary.jl).
- Debugging a positivity failure ("Per-substep positivity contract violated"):
  the message recommends a substep count. Use `[numerics].substep_schedule =
  "adaptive_cfl"` (entry-point default) and `max_steps_per_window`, or
  `require_substep_positivity = false` to keep the binary with a warning.

## Invariants

- Dry basis is the default: `[output].mass_basis` defaults to `"dry"`; the
  GEOS, ERA5 N320, and MERRA-2 writers reject other values; spectral dry basis
  requires `[input].thermo_dir`.
- `k = 1` is the model top: native GEOS CTM fields normalize after
  `detect_level_orientation`; GEOS-FP fallback physics uses its own validated
  order. MERRA-2 readers return top-down arrays, and canonical ERA5 N320
  GRIB fields are top-down. `cm` is zero at
  the top (`k = 1`) and surface (`k = Nz + 1`) interfaces.
- The LL and RG staging divergence closures require `B_ifc` with exactly
  `Nz + 1` interfaces; missing or mismatched coefficients raise an error.
- Balance before `cm`: horizontal fluxes are balanced against the target
  `(m_next - m) / (2 * steps)` (each substep applies them twice; see
  `MetDrivers.poisson_balance_target`), then `cm` is diagnosed from that explicit
  `dm`. The GEOS diagnostic closure `pressure_fixer` skips the balance;
  every non-default closure logs a warning.
- A kept binary passed the write-time replay gate (unless
  `[numerics] write_replay_check = false` skipped it) and the per-substep
  positivity gate against `positivity_cfl_limit` (default `0.95`, in
  `(0, 1]`). CS and LL check the palindrome outflow `2 * (out_x + out_y +
  out_z)` against `min(m, m_next)` (one shared check); RG checks each
  direction's outflow against `m`. With
  `require_substep_positivity = true` (default) a violation errors and deletes
  the staged file; with `false` it is kept with a warning.
- Outputs use unique sibling staging files from `AtomicFiles` and are
  atomically published after the gates.
- GEOS `mass_flux_dt` defaults to `450` s (`[preprocessing].mass_flux_dt_seconds`
  must be 100–3600 and divide 3600 exactly, warns outside 400–500); the GEOS
  writer uses `exact_steps_per_window(dt_met_seconds, mass_flux_dt)` source
  substeps per window, which throws on a non-integer ratio.
- `[numerics] float_type` is parsed by `ConfigChecks.parse_float_type`
  (`"Float32"`/`"Float64"`, any letter case; anything else throws). The default
  is `Float32` on the spectral path and `Float64` on the native path.
- `MergeAbovePressure` requires `target_min_thickness_Pa > 0` (`Inf` allowed).
- ERA5 spectral: `met_interval / dt` must be an integer (`exact_steps_per_window`).
- ERA5 → TM5 convection (`ec2tm_from_rates!`): UDMF/DDMF level `k` is the
  flux through the top of layer `k`, so callers pass `[GRIB levels 1..Nz; 0]`
  (interface `Nz + 1`, the ground, must be zero), and the cloud top is the
  layer above the first interface with flux, as in TM5; the downdraft
  detrainment of level `k` is read as that of layer `k - 1`, as the IFS
  stores it (TM5 reads it on layer `k`). Writers record
  `era5_tm5_convection_header` (`tm5_ec2tm_convention = "tm5_halflevel_v3"`);
  readers reject ERA5-derived TM5 sections without it.

## Related Docs And Tests

- Manual: [`overview.md`](../../docs/src/preprocessing/overview.md),
  [`spectral_era5.md`](../../docs/src/preprocessing/spectral_era5.md),
  [`geos_native_cs.md`](../../docs/src/preprocessing/geos_native_cs.md),
  [`conventions.md`](../../docs/src/preprocessing/conventions.md),
  [`binary_format.md`](../../docs/src/concepts/binary_format.md)
- Tests in [`../../test/core/`](../../test/core/): `test_preprocessor_unified_driver.jl`,
  `test_{ll,rg,cs}_preprocessor_contract.jl`, `test_preprocessor_substep_schedule.jl`,
  `test_replay_consistency.jl`, `test_global_ps_pin.jl`, `test_poisson_balance.jl`,
  `test_rg_poisson_balance.jl`, `test_vertical_transforms.jl`,
  `test_spectral_targets.jl`, `test_qv_longitude_normalization.jl`,
  `test_preprocessing_integrity.jl`, `test_preprocessing_cache_io.jl`; byte
  reproducibility in the shared `test_spectral_targets.jl`.
  End-to-end cases against recorded references: [`../../test/golden/`](../../test/golden/).

Panel indexing, the global face table, panel packing, geometry-tag parsing and
flat area helpers are owned by Grids; basis-tag conversion is owned by State.

ERA5 native GRIB geometry is implemented by the ERA5 source: `Sources/ERA5/era5_grib_geometry.jl`
defines `ERA5ReducedGaussianGeometry`, `read_era5_reduced_gaussian_geometry`,
and `read_era5_reduced_gaussian_mesh`; no runtime dependency on GRIB geometry
is required. Binary metadata and payload sizes delegate to MetDrivers.BinaryFormat.

## Depends on

Common → Vertical → Spectral → MassClosure → PhysicsInputs, then TransportBinary
and Targets, then the independent GEOS/ERA5/MERRA2 sources. Sources import lower
stages directly. No lower stage imports a source or the parent facade.

## Used by

The preprocessing CLI and package facade; existing public script and model imports stay available here.

## Shared helpers owned here

Only the configuration entrypoint and dispatch. Source-factory protocols and
filename formatting live in Common; concrete readers and native day drivers live
in their source modules. Shared CS endpoint mass/pin/delta helpers live in
Targets/CubedSphere; shared dry convection conversion lives in PhysicsInputs.

## Forward<->adjoint mirrors

None; preprocessing runs offline. The retained-spectrum evaluator can use
CUDA; each source uses the same lower binary replay and positivity contracts.

The optional `[preprocessing] spectral_flux_construction = "tm5_spectral"`
selects retained-spectrum PS and face integrals with independent vertical
forcing, moist layer balance, endpoint drying and `window_mean` sampling on
LL, RG and direct CS. `spectral_synthesis = "cpu"` selects the CPU reference; the TM5
default is `"gpu"`, which requires a loaded functional CUDA backend. It writes
v5 identity keys. See the manual page `preprocessing/tm5_spectral_fluxes.md`.

TM5 coefficient reads/caches are per hour, with two retained moist endpoints.
LL retains one completed lookahead output window; RG writes immediately.
Spectral owns direct quadrature and endpoint reduction; Targets owns the moist
layer balance, dry conversion and mean. MassClosure stays source independent.

ERA5 spectral LL/RG/CS can opt into live Calc_Kzz inputs with
`[preprocessing] include_tm5_pbl=true`. `entrypoint.jl` validates the topology,
hourly cadence and thermo path before IO. The optional v5 group is described
in PhysicsInputs and the target READMEs; native sources are deferred.

ConfigChecks owns entrypoint date/scalar/choice parsing; TOML dates and ISO
strings both work. Numeric settings reject Booleans; integer settings require
integers representable as Int. Vertical numeric-string and infinity spellings
retain their separate existing policy. Native mass-basis tags remain case
sensitive; spectral tags retain case-insensitive parsing.

The humidity-aware spectral dry pin uses compensated native and global sums.
Shared LL/RG/CS column balances leave roundoff global residuals proportional to
current column mass, avoiding polar amplification at the unchanged `1e-12`
Float64 replay tolerance. This affects every spectral/TM5 and native-source
caller of those balances, including regrids; native mass pins remain separate.
See the manual's mass-conservation page for equations and validation numbers.

On ERA5 2021-12-01 (1°, Float64 dry mass, 34 levels, 24 windows), replay
maxima decrease from 1.471e-12 to 5.823e-15 for TM5 and from
1.064e-12 to 6.107e-15 for point-sampled construction. Counts above
1e-12 decrease from 536 and 6 to zero. Maximum |global ΔM| per window decreases
from 135,695.388 to 666.004 kg (TM5), and from
121,982.453 to 659.033 kg (point-sampled).

The mass-proportional global-mode shift is enabled only for fixed dry-mass
targets, after Common's compensated mass-normalized budget guard (`1e-14`
for Float64; lower precision allows two-endpoint storage rounding). Moist and
unpinned paths retain their uniform global mode and original endpoint tendency.
TM5 LL/RG layer solves and standalone CS per-level solves retain original
projection arithmetic; only column calls select compensated projection dispatch.

The opt-in direct CS TM5 route synthesizes refined open rings, integrates
Cartesian mass flux along great-circle faces, conservatively integrates PS
and independent forcing over cells, and balances each moist layer with W.
It then uses shared endpoint drying/averaging and CS column/replay/write
contracts. The default CS LL staging path retains its arithmetic. See
`Targets/CubedSphere/README.md` for the file map and provenance keys.
