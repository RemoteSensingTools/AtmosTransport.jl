# Environment variables

Run behavior belongs in the TOML configuration. The environment variables
below are for paths, metadata, profiling and diagnostics; none of them changes
results unless noted. `test/core/test_environment_variables.jl` checks that the
package reads no others.

## Paths and metadata

| Variable | Effect | Read in |
|---|---|---|
| `ATMOSTRANSPORT_DATA_ROOT` | Root of `$ATMOSTRANSPORT_DATA_ROOT` in configured paths (default `~/data/AtmosTransport`). Any other `$NAME` or `${NAME}` in a path expands to that variable. | `expand_data_path` (`src/AtmosTransport.jl`) |
| `ATMOSTR_REGRID_CACHE_DIR` | Shared cache of conservative regridding weights, used for runtime surface fluxes and for preprocessing targets without `[grid] regridder_cache_dir` (default `~/.cache/AtmosTransport/cr_regridding`). | `default_regrid_cache_dir` (`src/Regridding/weights_io.jl`) |
| `ATMOSTR_SPECTRAL_CACHE_DIR` | Default spectral-coefficient cache of the ERA5 preprocessor; `[cache] spectral_coefficients_dir` overrides it. | `src/Preprocessing/Core/configuration.jl` |
| `ATMOSTR_SCRATCH_DIR`, `ATMOSTR_TMPDIR`, `SCRATCH`, `TMPDIR`, `TEMP`, `TMP` | Candidate directories, in this order, for extracting ERA5 surface archives. | `src/Preprocessing/PhysicsInputs/era5_surface_reader.jl` |
| `ATMOSTR_INSTITUTION` | `institution` attribute of NetCDF snapshot and observation files. | `src/Output/netcdf_schema.jl`, `src/Observations/Sampling/observation_netcdf.jl` |
| `USER`, `USERNAME` | `user` attribute of NetCDF snapshot files. | `src/Output/netcdf_schema.jl` |
| `NO_COLOR`, `TERM` | ANSI colors in the run summary only when `NO_COLOR` is unset or empty and `TERM` is set and not `dumb`. | `src/Models/Runner/DrivenRunner/configuration.jl` |

PoCL, which compiles the kernels for the CPU, reads this one itself; the
package does not:

| Variable | Effect |
|---|---|
| `POCL_CACHE_DIR` | Directory of the compiled CPU kernels (default `~/.cache/pocl`). Set it before Julia starts, for example when the home directory is small or slow. |

## Profiling and diagnostics

| Variable | Effect | Read in |
|---|---|---|
| `ATMOSTR_TIMERS`, `ATMOSTR_NVTX`, `ATMOSTR_ALLOC_TIMERS` | Section timers, NVTX ranges, and allocation counts within the timers (`1`, `true`, `on` or `yes`; `ATMOSTR_ALLOC_TIMERS` only together with `ATMOSTR_TIMERS`). | `src/SectionTimer.jl` |
| `ATMOSTR_PROFILE_GPU` | With timers on (`1`, `true`, `on` or `yes`): synchronize after each cubed-sphere sweep kernel and time the launch and the wait separately (slower). | `src/Operators/Advection/CubedSphere/cs_sweep_common.jl` |
| `ATMOS_OMEGA_TIMING` | Timing output of the GEOS OMEGA-consistent `cm` closure in the preprocessor. | `src/Preprocessing/Sources/GEOS/cubed_sphere_geos.jl` |
| `ERA5_N320_PROFILE` | `1`: per-window timing of the ERA5 N320 preprocessor. | `src/Preprocessing/Sources/ERA5/era5_n320_window.jl`, `era5_n320_to_cs.jl` |

## Removed

These were replaced by configuration keys and are now ignored.

| Variable | Replacement |
|---|---|
| `ATMOSTR_FORCE_PER_SUBSTEP_PHYSICS` | `[run] physics_cadence = "substep"` |
| `ATMOSTR_REPLAY_CHECK` | `[input] validate_replay = true` |
| `ATMOSTR_NO_REPLAY_CHECK` | none: the load-time replay check runs only when requested |
| `ATMOSTR_ENABLE_HORIZONTAL_POISSON_BALANCE` | none: the per-layer balance it selected was removed (every path that applies a Poisson balance uses the column balance; GEOS `pressure_fixer` keeps native fluxes) |
| `ATMOSTR_DISABLE_PREFETCH` | `[run] prefetch_windows = false` |
| `ATMOSTR_ASSERT_CS_BINARY_CFL` | `[advection] check_binary_cfl = true` |
| `ATMOSTR_NO_WRITE_REPLAY_CHECK` | `[numerics] write_replay_check = false` in the preprocessing config |

## Command-line runner

`scripts/run_transport.jl` reads these; the thread variables only when it runs
as a script, before the package loads (not when a Julia session includes it and
calls `main(args)`, as the golden harness does):

| Variable | Effect |
|---|---|
| `JULIA_NUM_THREADS` | Thread count. When it is unset and Julia runs one thread, the runner restarts itself with two threads (also after an explicit `--threads=1`). |
| `ATMOSTR_NO_AUTO_THREADS` | `1`: do not restart with two threads (needed to run with one thread). |
| `ATMOSTR_PROFILE_MODE` | `full`: CUDA activity profile of the whole run. `window`: profile a window of the run and then **end the process**, so the run does not finish. Applies when the config's `[architecture]` selects CUDA (whether or not CUDA is already loaded); other runs warn and run without a profile. |
| `ATMOSTR_PROFILE_WARMUP_SEC`, `ATMOSTR_PROFILE_DUR_SEC` | Start (default 120 s) and length (default 60 s) of the `window` profile. |
