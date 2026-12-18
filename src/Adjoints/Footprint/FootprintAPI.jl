# ---------------------------------------------------------------------------
# User-facing surface-emission footprint API.
#
#   * `run_cs_footprint_forward` — forward-only entry returning the
#     scalar value of an objective at final time.
#   * `cs_surface_emission_footprint` — main reverse-mode entry point for a
#     final-time objective.
#   * `cs_surface_emission_footprint_from_seed` — variant that takes an
#     explicit final-time adjoint seed (`dJ/drm_final`) instead of
#     constructing it from one of the built-in objectives.
#   * `_cs_surface_footprints` — the one checkpoint dispatch behind both
#     entry points and `cs_surface_flux_jacobian` (several objectives on one
#     recording). It builds the replay of the production step plan
#     (`_cs_replay_for_call`, which runs the setup guard) and the runtime of
#     the `tape` (`TapeRuntime.jl`), and hands both to the Full or Stride
#     driver (`_collect_footprints`). The 4D-Var gradient records during its
#     observation forward run instead and calls the drivers' phases itself
#     (`StrideCheckpoint.jl`).
# ---------------------------------------------------------------------------

"""
    run_cs_footprint_forward(..., objective; kwargs...) -> scalar

Run the cubed-sphere production step plan forward and return `objective` at
the final time. Optional `emission_rates[t][panel][i, j]` entries are surface
emission rates in model-storage units per second (dry mixing ratio × carrier
air mass per second, integrated over the cell) that the surface-flux operator
applies at the palindrome center of step `t`. Convert physical species-mass
inventories and per-area rates before calling this low-level API.

Each step is the production step of `schedule` (a [`CSStepSchedule`](@ref);
default: one step of `dt` per met window and the full operator suite every
step, as `TransportModel.step!`): the transport block — step-start halo
refresh, palindrome and its center — and, at the plan's cadence, the
convection column operator (`CMFMCConvection()`, `TM5Convection()` or
`CMFMCMatrixConvection`) and the air-mass resets. With `surface_flux = true`
(the default) the plan carries a surface-flux operator (zero rates when
`emission_rates = nothing`) and the palindrome center follows the diffusion
operator's `surface_flux_coupling`: `V(dt/2) -> emissions -> V(dt/2)`
(`SplitSurfaceFluxCoupling`) or `emissions -> V(dt)`
(`DiffusiveSurfaceFluxBoundary`); `surface_flux = false` replays a
configuration without surface sources, whose center is one solve `V(dt)`.
Kz diffusion requires `diffusion_layer_thickness`: six `(Nc, Nc, Nz)` panels
of layer thickness [m], one tuple for every step or one per step (a met
window's steps may share one tuple); Dkg fields and TM5 Calc_Kzz read none
(`nothing`). The replay owns its diffusion workspace and copies the step's
layer thickness into it; it never writes the caller's panels. `flux_scale` multiplies all transport fluxes and is shared
with the tape/reverse APIs so forward finite differences exercise the same
model trajectory.

`met_source` (an [`AbstractCSWindowSource`](@ref), e.g. the
[`HostCSWindowSource`](@ref) of `cs_adjoint_inputs(sim; residency = :host)`)
supplies the met per window instead: pass `nothing` for the three per-step
flux vectors and omit `diffusion_op`, `diffusion_layer_thickness`,
`convection_forcing` and `flux_scale` (an `ArgumentError` otherwise); the
schedule then carries no reset targets (the source's windows do).
"""
function run_cs_footprint_forward(panels_rm0, panels_m0,
                                  panels_am_steps,
                                  panels_bm_steps,
                                  panels_cm_steps,
                                  mesh::CubedSphereMesh,
                                  objective::AbstractCSFootprintObjective;
                                  met_source::Union{Nothing, AbstractCSWindowSource} = nothing,
                                  scheme = PPMScheme(NoLimiter()),
                                  dt = nothing,
                                  schedule = nothing,
                                  surface_flux::Bool = true,
                                  flux_scale = one(eltype(panels_rm0[1])),
                                  cfl_limit = DEFAULT_CFL_LIMIT,
                                  emission_rates = nothing,
                                  diffusion_op = NoDiffusion(),
                                  diffusion_layer_thickness = nothing,
                                  diffusion_meteo = nothing,
                                  convection_op = NoConvection(),
                                  convection_forcing = nothing,
                                  convection_workspace = nothing)
    return _run_cs_footprint_forward(panels_rm0, panels_m0,
                                     panels_am_steps, panels_bm_steps, panels_cm_steps,
                                     mesh, objective;
                                     met_source, scheme, dt, schedule, surface_flux, flux_scale,
                                     cfl_limit, emission_rates,
                                     diffusion_op, diffusion_layer_thickness, diffusion_meteo,
                                     convection_op, convection_forcing, convection_workspace)
end

"""
    cs_surface_emission_footprint(..., objective; kwargs...) -> CSFootprintResult

Generate reverse-mode footprints for a scalar final-time objective with
respect to surface-emission rates at each prior model step.

The tape is recorded from the production step plan of `schedule` (a
[`CSStepSchedule`](@ref); default: one step of `dt` per met window, the full
operator suite every step), with a surface-flux operator in the plan (zero
rates unless `base_emission_rates` is given), and walked backwards with each
operator's adjoint. `require_adjoint_support` rejects a plan with an operator
the tape cannot transpose before anything is recorded.

Supported CS schemes are the split-sweep `UpwindScheme()`,
`SlopesScheme(NoLimiter())`, `PPMScheme(NoLimiter())` and monotone
`PPMScheme()` or CW84 PPM with default or FV3 vertical sweeps, and
`LinRoodPPMScheme` (ORD 5 or 7) with upwind or FV3
`kord = 8` vertical transport. The limited PPM paths, including the FV3
vertical sweeps, store tracer branch states from the base trajectory; pass
`base_emission_rates` when differentiating around nonzero surface emissions.
Optional `ImplicitVerticalDiffusion` support transposes the Backward-Euler
column solve in kernels on CPU/GPU and uses the runtime's surface-flux
coupling at the palindrome center (`V(dt/2) -> emissions -> V(dt/2)`, or
`emissions -> V(dt)` with `DiffusiveSurfaceFluxBoundary`). Optional
`CMFMCConvection` support transposes the well-mixed sub-cloud, updraft, and
tendency passes; optional `TM5Convection` and `CMFMCMatrixConvection` support
replays the same column matrix and applies the transposed LU solve, at the
plan's physics cadence (every step, or once per met window over the window).

The replay uses the caller's convection workspace with the persistent state
of a fresh run (its ledger carry and CFL cache are reset when a replay
starts); do not pass a live production model's convection workspace. The
diffusion layer thickness (`diffusion_layer_thickness`, as for
`run_cs_footprint_forward`) is only read; the replay owns the diffusion
workspace and the reverse solves' scratch. `cs_adjoint_inputs(sim)` captures
every input of a `DrivenSimulation` configuration, with a fresh convection
workspace.

`tape` defaults to [`AutoTape`](@ref), which resolves and reserves a concrete
[`AdjointTape`](@ref) from the schedule, memory budgets and supplied
constraints before recording. An explicit `AdjointTape` fixes the content,
storage and checkpoint schedule and is reserved without replacement.
`TapeReservationError` means no reservation fits; `TapeReservationExceeded`
means recording outgrew the reservation. Stride may retain a `resident_tail`
recorded by the forward run and use pinned host `snapshots` for the head.
The call reuses its pools and frees them when it returns. The Lin–Rood tape
is device-only; its horizontal records remain outside the pools and are
sized by counting.

`met_source` replaces the per-step met arguments, as for
`run_cs_footprint_forward`. A streamed source (`HostCSWindowSource`) keeps
a few met windows on the device, so the tape must record one window at a
time: `AdjointTape(; checkpoint = MetWindowCheckpoint(...))` or
`AutoTape(; checkpoint = MetWindowCheckpoint(...))`; Full, Stride,
`AirMassTape` and an unconstrained `AutoTape()` are an `ArgumentError`
before anything runs. Lin–Rood tapes are then sized from window 1 and the
longest later window instead of a counting run over every step.
"""
function cs_surface_emission_footprint(panels_rm0, panels_m0,
                                       panels_am_steps,
                                       panels_bm_steps,
                                       panels_cm_steps,
                                       mesh::CubedSphereMesh,
                                       objective::AbstractCSFootprintObjective;
                                       met_source::Union{Nothing, AbstractCSWindowSource} = nothing,
                                       scheme::CSAdjointSupportedScheme = PPMScheme(NoLimiter()),
                                       dt = nothing,
                                       schedule = nothing,
                                       flux_scale = one(eltype(panels_rm0[1])),
                                       cfl_limit = DEFAULT_CFL_LIMIT,
                                       base_emission_rates = nothing,
                                       diffusion_op = NoDiffusion(),
                                       diffusion_layer_thickness = nothing,
                                       diffusion_meteo = nothing,
                                       convection_op = NoConvection(),
                                       convection_forcing = nothing,
                                       convection_workspace = nothing,
                                       tape::Union{AdjointTape, AutoTape} = AutoTape())
    return only(_cs_objective_footprints(
        panels_rm0, panels_m0, panels_am_steps, panels_bm_steps, panels_cm_steps,
        mesh, (objective,);
        met_source, scheme, dt, schedule, flux_scale, cfl_limit, base_emission_rates,
        diffusion_op, diffusion_layer_thickness, diffusion_meteo,
        convection_op, convection_forcing, convection_workspace, tape))
end

# The footprints of several final-time objectives on one trajectory, with the
# keywords (and defaults) of `cs_surface_emission_footprint`. Every checkpoint
# schedule records (and re-records each stride window) once for all
# objectives.
# `cs_surface_flux_jacobian` calls it with all of its objectives.
function _cs_objective_footprints(panels_rm0, panels_m0,
                                  panels_am_steps,
                                  panels_bm_steps,
                                  panels_cm_steps,
                                  mesh::CubedSphereMesh,
                                  objectives;
                                  met_source::Union{Nothing, AbstractCSWindowSource} = nothing,
                                  scheme::CSAdjointSupportedScheme = PPMScheme(NoLimiter()),
                                  dt = nothing,
                                  schedule = nothing,
                                  flux_scale = one(eltype(panels_rm0[1])),
                                  cfl_limit = DEFAULT_CFL_LIMIT,
                                  base_emission_rates = nothing,
                                  diffusion_op = NoDiffusion(),
                                  diffusion_layer_thickness = nothing,
                                  diffusion_meteo = nothing,
                                  convection_op = NoConvection(),
                                  convection_forcing = nothing,
                                  convection_workspace = nothing,
                                  tape::Union{AdjointTape, AutoTape} = AutoTape())
    Nz = size(panels_rm0[1], 3)
    starts = [_ObjectiveStart(objective) for objective in objectives]
    foreach(start -> _validate_start(start, mesh, Nz), starts)
    return _cs_surface_footprints(panels_rm0, panels_m0,
                                  panels_am_steps, panels_bm_steps, panels_cm_steps,
                                  mesh, starts;
                                  met_source, scheme, tape, dt, schedule, flux_scale, cfl_limit,
                                  base_emission_rates,
                                  diffusion_op, diffusion_layer_thickness, diffusion_meteo,
                                  convection_op, convection_forcing, convection_workspace)
end

"""
    cs_surface_emission_footprint_from_seed(final_adjoint_rm, panels_m0,
                                            panels_am_steps, panels_bm_steps,
                                            panels_cm_steps, mesh; kwargs...)

General reverse-pass entry point. `final_adjoint_rm` is an `NTuple{6}` of
halo-padded adjoint tracer-mass arrays containing `dJ/drm_final` for any
scalar objective or observation operator; only its interior is read (the halos
of the final state are not prognostic, so halo entries are ignored). The
reverse pass and surface-gradient accumulation use the same CPU/GPU kernels as
`cs_surface_emission_footprint`.

With `surface_flux = true` (the default) the step plan carries a surface-flux
operator and the result holds the emission footprints. `surface_flux = false`
replays a configuration without surface sources (palindrome center `V(dt)`):
the result's `footprints` are empty and `initial_adjoint` is the
initial-condition sensitivity `dJ/drm_0`, which every result also carries.
`tape` defaults to [`AutoTape`](@ref) and `met_source` replaces the per-step
met, as for `cs_surface_emission_footprint`.
"""
function cs_surface_emission_footprint_from_seed(final_adjoint_rm::NTuple{6},
                                                 panels_m0,
                                                 panels_am_steps,
                                                 panels_bm_steps,
                                                 panels_cm_steps,
                                                 mesh::CubedSphereMesh;
                                                 met_source::Union{Nothing, AbstractCSWindowSource} = nothing,
                                                 scheme::CSAdjointSupportedScheme = PPMScheme(NoLimiter()),
                                                 dt = nothing,
                                                 schedule = nothing,
                                                 surface_flux::Bool = true,
                                                 flux_scale = one(eltype(panels_m0[1])),
                                                 cfl_limit = DEFAULT_CFL_LIMIT,
                                                 base_panels_rm0 = nothing,
                                                 base_emission_rates = nothing,
                                                 diffusion_op = NoDiffusion(),
                                                 diffusion_layer_thickness = nothing,
                                                 diffusion_meteo = nothing,
                                                 convection_op = NoConvection(),
                                                 convection_forcing = nothing,
                                                 convection_workspace = nothing,
                                                 tape::Union{AdjointTape, AutoTape} = AutoTape())
    # The tape is recorded around `base_panels_rm0`, zero when unspecified; it
    # matters only for the limited schemes, whose reverse replays branches of
    # the base trajectory.
    tape_rm0 = base_panels_rm0 === nothing ?
        zeros_like(ntuple(p -> panels_m0[p], 6)) :
        base_panels_rm0
    return only(_cs_surface_footprints(
        tape_rm0, panels_m0, panels_am_steps, panels_bm_steps, panels_cm_steps,
        mesh, [_SeedStart(final_adjoint_rm)];
        met_source, scheme, tape, dt, schedule, surface_flux, flux_scale, cfl_limit,
        base_emission_rates,
        diffusion_op, diffusion_layer_thickness, diffusion_meteo,
        convection_op, convection_forcing, convection_workspace))
end

# ---------------------------------------------------------------------------
# The one checkpoint dispatch behind every reverse pass
# ---------------------------------------------------------------------------

"""
    _cs_surface_footprints(tape_rm0, panels_m0, panels_am_steps, panels_bm_steps,
                           panels_cm_steps, mesh, starts; met_source, scheme, tape, dt,
                           schedule, surface_flux, flux_scale, cfl_limit,
                           base_emission_rates, diffusion_op, diffusion_layer_thickness,
                           diffusion_meteo, convection_op, convection_forcing,
                           convection_workspace)
        -> Vector{CSFootprintResult}

One `CSFootprintResult` per adjoint start in `starts` (`_ObjectiveStart`,
`_SeedStart`), on the replay of every step of the step plan recorded around
`tape_rm0` and `base_emission_rates`. Validates the inputs, the tape and the
plan's adjoint support once, then runs the Full or Stride driver of
`tape.checkpoint` with a runtime of `tape` that is released when it returns.
The public footprint entry points and `cs_surface_flux_jacobian` come
through here.
"""
function _cs_surface_footprints(tape_rm0, panels_m0,
                                panels_am_steps,
                                panels_bm_steps,
                                panels_cm_steps,
                                mesh::CubedSphereMesh,
                                starts::AbstractVector;
                                met_source,
                                scheme::CSAdjointSupportedScheme,
                                tape::Union{AdjointTape, AutoTape},
                                dt = nothing,
                                schedule = nothing,
                                surface_flux::Bool = true,
                                flux_scale,
                                cfl_limit,
                                base_emission_rates,
                                diffusion_op,
                                diffusion_layer_thickness,
                                diffusion_meteo,
                                convection_op,
                                convection_forcing,
                                convection_workspace)
    _require_tape_supported(scheme, tape, met_source)
    replay, step_dt = _cs_replay_for_call(tape_rm0, panels_m0, panels_am_steps, panels_bm_steps,
                                          panels_cm_steps, mesh; met_source, scheme, dt, schedule,
                                          surface_flux, base_emission_rates, flux_scale,
                                          cfl_limit, diffusion_op, diffusion_layer_thickness,
                                          diffusion_meteo, convection_op, convection_forcing,
                                          convection_workspace)
    return _with_tape_runtime(runtime -> _collect_footprints(replay, starts, step_dt, runtime), tape)
end
