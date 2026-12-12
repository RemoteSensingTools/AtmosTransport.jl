# src/Operators/Advection/ - Agent Instructions

Adds to `src/Operators/AGENTS.md`, `src/AGENTS.md` and the root `AGENTS.md`.

- Advection sweeps must ping-pong source and destination arrays. In-place sweep
  updates break mass conservation.
- Cubed-sphere code uses the GEOS file panel convention. Panel connectivity and
  edge orientation live in `src/Grids/PanelConnectivity.jl`; the halo fills and
  seam-flux signs that use them are in `src/Operators/Advection/CubedSphere/`
  (`HaloExchange.jl`, `CubedSphereSeams.jl`).
- New advection scheme: add the type in `src/Operators/Advection/Reconstruction/schemes.jl`,
  implement its face fluxes in `src/Operators/Advection/Reconstruction/reconstruction.jl`
  (adjoint mirror: `src/Operators/Advection/CubedSphere/AdvectionAdjoint.jl`), wire it
  into the sweep path, and add uniform-field, mass-conservation, adjoint, and
  CPU/GPU tests.

More in `src/Operators/Advection/README.md`: Layout and entry points,
Numerical contracts, Forward<->adjoint mirrors, Tests; and in the READMEs of
`Reconstruction/`, `Structured/` and `CubedSphere/`.
