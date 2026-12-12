# src/Operators/ - Agent Instructions

Adds to `src/AGENTS.md` and the root `AGENTS.md`; `Advection/AGENTS.md` adds to this one.

- Submodules, in dependency order: `Diffusion -> SurfaceFlux -> Convection ->
  Advection -> Chemistry -> StepPlans`. `StepPlans` composes a step and owns the
  emission/diffusion midpoint of the advection Strang palindrome; Advection
  only calls the abstract `apply_midpoint!` hook (`NoMidpoint` by default).
- New operator: ship a `No<Operator>` default, keep the
  `apply!(state, meteo, grid, op, dt; workspace)` contract, wire it through
  `TransportModel` and `Operators.StepPlans` (operators applied at the
  palindrome midpoint go through its `TransportMidpoint`), and test that the
  default path is bit-exact to the explicit no-op path.
- If surface emissions disappear in column means, diffusion is probably
  disabled.

More in `src/Operators/README.md`: Runtime Composition Today, Include-Order
Dependencies, Common Tasks, Cross-Dependencies, Forward<->adjoint mirrors.
