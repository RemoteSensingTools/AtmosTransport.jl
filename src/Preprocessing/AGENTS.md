# src/Preprocessing/ - Agent Instructions

Adds to `src/AGENTS.md` and the root `AGENTS.md`.

## Pipeline and binaries

- `Preprocessing`, in pipeline order: `Common` (folder `Core/`) -> `Vertical`
  -> `Spectral` -> `MassClosure` -> `PhysicsInputs` -> `TransportBinary` ->
  `LatLonTarget` / `ReducedGaussianTarget` / `CubedSphereTarget` (folder
  `Targets/`) -> `GEOS`, `ERA5`, `MERRA2` (folder `Sources/`). The root owns
  only the config entry point, which dispatches to the `process_day` methods
  of the targets (ERA5 spectral) and the sources.
- Preprocessing must Poisson-balance horizontal fluxes before diagnosing `cm`.
- Dry-basis binaries and the explicit-`dm` `cm` closure: `src/AGENTS.md`,
  Cross-cutting physical contracts.

## Sources

- GEOS `MFXC` and `MFYC` are accumulated over the dynamics timestep, not the
  1-hour met interval. Use `mass_flux_dt_seconds = 450`.
- Wrong vertical level ordering causes extreme CFL and NaNs. Readers
  auto-detect GEOS-FP vs GEOS-IT ordering.
- GEOS exports mixed moisture conventions: horizontal mass fluxes are dry,
  while `DELP`, `CMFMC`, and `DTRAIN` are moist.
- FFTW `bfft` is the unnormalized inverse used for spectral synthesis. Do not
  divide by `N`.
- ERA5 spectral preprocessing pins global-mean `ps`; otherwise raw ERA5
  analysis drifts in total mass.

More in [`src/Preprocessing/README.md`](README.md) and in the README of each
stage folder.
