# ---------------------------------------------------------------------------
# CMFMCConvection kernel + inline helpers.
#
# Ports from GEOS-Chem `convection_mod.F90:DO_RAS_CLOUD_CONVECTION` in its
# update order (equations: "The RAS column update" in
# docs/src/for_tm5_gchp_users/operators_on_binaries.md):
#
#   1. **Well-mixed sub-cloud layer**: the layers below the cloud base mix
#      with the cloud-base inflow (convection_mod.F90:738-782); the cloud-base
#      layer itself is left as it is.
#   2. **Updraft**: enters the cloud base with the mixed sub-cloud air and
#      entrains the cloud-base layer as it was before the exchange (776, 917).
#   3. **Level update** in flux form; the cloud-base layer takes the sub-cloud
#      exchange through its bottom edge (`T1 + T4`, 991-999).
#
# No positivity clamp by default: GEOS-Chem's `Q + DELQ < 0` clip is not
# conservative and makes the operator nonlinear, which the adjoint cannot
# transpose (`clamp = true`, cubed sphere, adds it with a column rescale).
#
# Convention: `k=1=TOA`, `k=Nz=surface`.
# CMFMC is stored at interfaces: `cmfmc[i, j, k]` = flux at the TOP
# of layer k (going UP), so `cmfmc[i, j, k+1]` = flux at the BOTTOM
# of layer k (from below). The pass directions reflect this:
#
#   Pass 1 (updraft, bottom-to-top): k = Nz down to 1, but in practice
#     only active between cloud base and cloud top.
#   Pass 2 (tendency, top-to-bottom): k = 1 up to Nz (our "top-down"
#     equals increasing k).
#
# No field type parameter on CMFMCConvection: the operator is
# basis-polymorphic; the consumer contract is "CMFMC and DTRAIN must
# match state.air_mass basis".
#
# Imports come from the parent `Convection.jl` module; this file is
# `include`d into that module scope.
# ---------------------------------------------------------------------------

# =========================================================================
# Numerical tiny — "treat as zero" threshold for cmfmc/dtrain
# comparisons and column-mass guards. It is the same `1e-14` in every
# floating-point type, GEOS-Chem's `TINYNUM` (convection_mod.F90):
#
#   - It is a physics switch in two places: a column convects only if some
#     |cmfmc| exceeds it (with the CMFMC-edge cloud base, the base is the
#     largest k with |cmfmc[k+1]| > tiny), and the sub-cloud layers mix only
#     if `cmfmc_at_cldbase > tiny` (GEOS-Chem's `CMFMC(CLDBASE-1) > TINYNUM`).
#     Both compare stored binary values, and a Float32 binary holds values
#     far below 1e-6 exactly, so a precision-dependent threshold made Float32
#     and Float64 runs of the same binary different models: with `1f-6` for
#     Float32, weak-updraft columns convected only in Float64, and the
#     CMFMC-edge cloud base differed in 8.6 % of C24 MERRA-2 column-windows.
#   - Every other guard (`cmout > tiny`, `m > tiny`, `bmass > tiny`)
#     protects a division; `1f-14` is a normal Float32 number, so these
#     divisions stay finite.
#
# Previously the kernels used `FT(1e-30)`, and later `1f-6` for Float32.
# =========================================================================

@inline _cmfmc_tiny(::Type{T}) where {T <: AbstractFloat} = T(1e-14)

# =========================================================================
# Inline helpers, dispatch-ready for future wet scavenging.
# =========================================================================

"""
    _cmfmc_updraft_mix(qc_below, q_env, cmfmc_below, entrn, cmout, tiny)
        -> (qc_post_mix, qc_scav)

Updraft mixing at one level: environment air (`q_env`) mixes with
updraft air from below (`qc_below`) in mass-weighted proportion.

# Inert-tracer version

Returns `(qc, zero(qc))` — `qc` is the post-mix concentration, the
scavenging fraction is identically zero. A future wet-deposition
plan adds a method that splits `qc` into `(qc_pres, qc_scav)` keyed
on a solubility trait parameter. That plan must also exclude scavenged
columns from the column mass ledger (see `_cmfmc_conserving_column`),
which would otherwise return small scavenged amounts to the column.

# Arguments

- `qc_below` — updraft concentration from the layer below (pre-mix).
- `q_env` — environment mixing ratio at the current layer.
- `cmfmc_below` — inflow mass flux from below [kg / m² / s].
- `entrn` — environment air entrained into the updraft
  [kg / m² / s]. After the post-2026-05-24 audit (C3) the caller
  guards `entrn ≥ 0 && cmout > tiny` and falls back to
  `qc = qc_below` when the guard fails; this helper therefore only
  runs in the well-formed regime where `entrn ≥ 0` is guaranteed.
- `cmout` — total outflow from the updraft [kg / m² / s].
- `tiny` — small-value threshold; in the guarded calling pattern
  `cmout > tiny` is enforced by the caller, but the helper keeps
  the `cmout ≤ tiny → qc = q_env` fall-through for direct callers
  (e.g. unit tests that exercise the helper outside the kernel).
"""
@inline function _cmfmc_updraft_mix(qc_below, q_env, cmfmc_below, entrn, cmout, tiny)
    if cmout > tiny
        qc = (cmfmc_below * qc_below + entrn * q_env) / cmout
    else
        qc = q_env
    end
    return qc, zero(qc)
end

# =========================================================================
# Column mass ledger (see `_ledger_deposit` and the TM5 ledger in
# tm5_column_solve.jl, whose helpers are shared). The flux-form update below
# conserves column tracer mass by construction, but each layer's new mass is
# written as `q · m` in the working precision: a change below half an ulp of
# the stored mass vanishes, with one sign where the mixing ratio falls with
# height. Compensated column sums before and after the update give the
# residual, which goes to the largest layer; what that layer cannot hold is the
# column's carry for its next update.
#
# The ledger runs only where the update conserves by construction:
#   - no flux through the model top (`cmfmc` at the top interface is exactly
#     zero; otherwise `Φ(1)` leaves the column);
#   - every layer holds air (`m > tiny` and `m / area > tiny`); a layer below
#     that is emptied or skipped by the passes, which does not conserve;
#   - no positivity clamp (`clamp = true` rescales the column instead).
# Elsewhere the update is left as it is, so a leak stays visible in budgets
# (inside the ledgered columns, a leak below the residual bound would not be).
#
# Wet scavenging: the `qc_scav` part of `_cmfmc_updraft_mix` is zero for the
# inert tracers handled today. Scavenging removes tracer mass on purpose, and
# the ledger would put small removals back. When wet deposition is added, a
# column whose tracer is scavenged must not be ledgered (or its scavenged mass
# must be added to `before`); extend this condition then.

# =========================================================================
@inline function _cmfmc_conserving_column(cmfmc_top, cell_area, Nz, tiny, air_mass, cell...)
    iszero(cmfmc_top) || return false
    @inbounds for k in 1:Nz
        m = air_mass[cell..., k]
        (m > tiny && m / cell_area > tiny) || return false
    end
    return true
end

# =========================================================================
# CFL sub-cycling
# =========================================================================

# The scan runs where the fields live. On a GPU one work item per column
# computes the column maximum of `|cmfmc| · dt / bmass` over its Nz + 1
# interfaces and a single reduction combines the per-column values, which
# avoids copying three full fields to the host once per window. On the CPU a
# level-by-level loop reads the fields contiguously. The maximum adds no
# rounding and is order-independent; each ratio uses the same IEEE operations
# everywhere (`bmass = m / area`, then one multiply and one divide), and
# identity with the host value is checked by the CPU, CUDA and Metal tests.
#
# NaN handling is explicit because device `min`/`max` differ by backend (Metal's
# fmin/fmax return the non-NaN argument): as with Julia's `min`/`max` on the
# host, a NaN layer mass skips its interface and a NaN ratio makes the result
# NaN, which `_get_or_compute_n_sub!` rejects.
@inline _nan_min(a, b) = (isnan(b) | (b < a)) ? b : a
@inline _nan_max(a, b) = (isnan(b) | (b > a)) ? b : a

# `|c| · dt / bmass` at one interface, pessimized against the thinner adjacent
# layer (smaller bmass → larger CFL); `m_above`/`m_below` are the adjacent layer
# masses (the same layer at the top and bottom interfaces). Zero, which leaves a
# running maximum unchanged, when that mass is not positive or NaN. `bmass` has
# units kg/m² and CMFMC kg/m²/s, so the ratio is dimensionless.
@inline function _cmfmc_interface_cfl(c, m_above, m_below, area::FT, dt::FT) where FT
    bmass = _nan_min(m_above, m_below) / area
    return bmass > zero(FT) ? abs(c) * dt / bmass : zero(FT)
end

# Layers adjacent to interface `k` (1 = model top, Nz + 1 = surface).
@inline _cmfmc_interface_layers(k, Nz) = (max(k - 1, 1), min(k, Nz))

# Column maximum over the Nz + 1 interfaces; `m(k)` is the layer air mass and
# `f(k)` the interface mass flux.
@inline function _cmfmc_column_max_cfl(f::F, m::M, area::FT, dt::FT, Nz::Int) where {F, M, FT}
    worst = zero(FT)
    for k in 1:(Nz + 1)
        ka, kb = _cmfmc_interface_layers(k, Nz)
        worst = _nan_max(worst, _cmfmc_interface_cfl(f(k), m(ka), m(kb), area, dt))
    end
    return worst
end

# Host scans, level by level so the inner loop reads contiguous memory. They use
# Julia's `min`/`max`, which propagate NaN exactly like `_nan_min`/`_nan_max`
# (same results) and keep the reduction vectorizable on the CPU.
@inline function _cmfmc_host_interface_cfl(c, m_above, m_below, area::FT, dt::FT) where FT
    bmass = min(m_above, m_below) / area
    return ifelse(bmass > zero(FT), abs(c) * dt / bmass, zero(FT))
end

function _cmfmc_host_max_cfl(cmfmc::Array{FT, 3}, air_mass::Array{FT, 3},
                             cell_areas_y::Array, dt::FT) where FT
    Nx, Ny, Nz = size(air_mass)
    worst = zero(FT)
    @inbounds for k in 1:(Nz + 1)
        ka, kb = _cmfmc_interface_layers(k, Nz)
        for j in 1:Ny
            area = FT(cell_areas_y[j])
            for i in 1:Nx
                worst = max(worst, _cmfmc_host_interface_cfl(cmfmc[i, j, k], air_mass[i, j, ka],
                                                             air_mass[i, j, kb], area, dt))
            end
        end
    end
    return worst
end

function _cmfmc_host_max_cfl(cmfmc::Array{FT, 2}, air_mass::Array{FT, 2},
                             cell_areas::Array, dt::FT) where FT
    ncell, Nz = size(air_mass)
    worst = zero(FT)
    @inbounds for k in 1:(Nz + 1)
        ka, kb = _cmfmc_interface_layers(k, Nz)
        for c in 1:ncell
            worst = max(worst, _cmfmc_host_interface_cfl(cmfmc[c, k], air_mass[c, ka],
                                                         air_mass[c, kb], FT(cell_areas[c]), dt))
        end
    end
    return worst
end

# One cubed-sphere panel; `air_mass` carries `Hp` halo cells.
function _cmfmc_host_max_cfl(cmfmc::Array{FT, 3}, air_mass::Array{FT, 3},
                             cell_areas::Array{<:Any, 2}, dt::FT, Hp::Int) where FT
    Nc_x, Nc_y = size(cell_areas)
    Nz = size(air_mass, 3)
    worst = zero(FT)
    @inbounds for k in 1:(Nz + 1)
        ka, kb = _cmfmc_interface_layers(k, Nz)
        for j in 1:Nc_y, i in 1:Nc_x
            worst = max(worst, _cmfmc_host_interface_cfl(cmfmc[i, j, k], air_mass[i + Hp, j + Hp, ka],
                                                         air_mass[i + Hp, j + Hp, kb],
                                                         FT(cell_areas[i, j]), dt))
        end
    end
    return worst
end

# Structured lat-lon: air_mass (Nx, Ny, Nz), cmfmc (Nx, Ny, Nz + 1), areas by latitude.
@kernel function _cmfmc_ll_column_cfl_kernel!(worst, @Const(cmfmc), @Const(air_mass),
                                              @Const(cell_areas_y), dt, Nz)
    i, j = @index(Global, NTuple)
    FT = eltype(worst)
    @inbounds worst[i, j] = _cmfmc_column_max_cfl(k -> @inbounds(cmfmc[i, j, k]),
                                                  k -> @inbounds(air_mass[i, j, k]),
                                                  FT(cell_areas_y[j]), dt, Nz)
end

# Face-indexed: air_mass (ncell, Nz), cmfmc (ncell, Nz + 1), per-cell areas.
@kernel function _cmfmc_faceindexed_column_cfl_kernel!(worst, @Const(cmfmc), @Const(air_mass),
                                                       @Const(cell_areas), dt, Nz)
    c = @index(Global)
    FT = eltype(worst)
    @inbounds worst[c] = _cmfmc_column_max_cfl(k -> @inbounds(cmfmc[c, k]),
                                               k -> @inbounds(air_mass[c, k]),
                                               FT(cell_areas[c]), dt, Nz)
end

# Cubed-sphere panel: air_mass carries Hp halo cells; cmfmc and areas are interior-only.
@kernel function _cmfmc_cs_column_cfl_kernel!(worst, @Const(cmfmc), @Const(air_mass),
                                              @Const(cell_areas), dt, Hp, Nz, p)
    i, j = @index(Global, NTuple)
    FT = eltype(worst)
    @inbounds worst[i, j, p] = _cmfmc_column_max_cfl(k -> @inbounds(cmfmc[i, j, k]),
                                                     k -> @inbounds(air_mass[i + Hp, j + Hp, k]),
                                                     FT(cell_areas[i, j]), dt, Nz)
end

# Run on the fields' common backend. Fields split across backends, and CPU
# fields that are not `Array`s (views, wrappers, `OffsetArray`s), are scanned as
# host `Array`s: the scans index from 1 under `@inbounds`, and `Array` rejects
# non-one-based axes with a `DimensionMismatch`. Inputs that already are
# `Array`s are not copied.

# An array type without a KernelAbstractions backend (a custom host array, for
# which `get_backend` throws an `ArgumentError`) is scanned as a host `Array`.
function _cmfmc_backend_or_nothing(a)
    try
        return get_backend(a)
    catch err
        err isa ArgumentError || rethrow()
        return nothing
    end
end

function _cmfmc_cfl_scan_backend(arrays)
    backend = _cmfmc_backend_or_nothing(first(arrays))
    if backend !== nothing && all(a -> _cmfmc_backend_or_nothing(a) == backend, arrays) &&
       (!(backend isa KernelAbstractions.CPU) || all(a -> a isa Array, arrays))
        return backend, arrays
    end
    return KernelAbstractions.CPU(), map(host_array, arrays)
end

"""
    _cmfmc_max_cfl(cmfmc, air_mass, cell_areas, dt) -> FT

Scan one window's CMFMC field and return the grid-maximum
`|cmfmc| · dt / bmass` ratio, where `bmass = air_mass / cell_area` (kg/m²)
of the thinner layer adjacent to each interface.

Returns the state's floating-point type `FT`, or NaN when a ratio is NaN.
Runs on the fields' common backend (column kernels on GPUs, a level-by-level
loop on the CPU); CPU inputs that are not `Array`s and fields split across
backends are scanned as host `Array`s. The maximum adds no rounding and each
ratio uses the same IEEE operations on every backend; equality with the host
value is tested on CPU, CUDA and Metal.
"""
function _cmfmc_max_cfl(cmfmc::AbstractArray{FT, 3},
                        air_mass::AbstractArray{FT, 3},
                        cell_areas_y::AbstractVector,
                        dt::Real) where FT
    backend, (cmfmc, air_mass, cell_areas_y) =
        _cmfmc_cfl_scan_backend((cmfmc, air_mass, cell_areas_y))
    backend isa KernelAbstractions.CPU &&
        return _cmfmc_host_max_cfl(cmfmc, air_mass, cell_areas_y, FT(dt))
    Nx, Ny, Nz = size(air_mass)
    worst = KernelAbstractions.allocate(backend, FT, Nx, Ny)
    _cmfmc_ll_column_cfl_kernel!(backend, (16, 16))(worst, cmfmc, air_mass, cell_areas_y,
                                                    FT(dt), Nz; ndrange = (Nx, Ny))
    return mapreduce(identity, _nan_max, worst; init = zero(FT))
end

function _cmfmc_max_cfl(cmfmc::AbstractArray{FT, 2},
                        air_mass::AbstractMatrix{FT},
                        cell_areas::AbstractVector,
                        dt::Real) where FT
    backend, (cmfmc, air_mass, cell_areas) =
        _cmfmc_cfl_scan_backend((cmfmc, air_mass, cell_areas))
    backend isa KernelAbstractions.CPU &&
        return _cmfmc_host_max_cfl(cmfmc, air_mass, cell_areas, FT(dt))
    ncell, Nz = size(air_mass)
    worst = KernelAbstractions.allocate(backend, FT, ncell)
    _cmfmc_faceindexed_column_cfl_kernel!(backend, 256)(worst, cmfmc, air_mass, cell_areas,
                                                        FT(dt), Nz; ndrange = ncell)
    return mapreduce(identity, _nan_max, worst; init = zero(FT))
end

function _cmfmc_max_cfl(cmfmc::NTuple{6, <:AbstractArray{FT, 3}},
                        air_mass::NTuple{6, <:AbstractArray{FT, 3}},
                        cell_areas::NTuple{6, <:AbstractMatrix},
                        dt::Real) where FT
    backend, arrays = _cmfmc_cfl_scan_backend((cmfmc..., air_mass..., cell_areas...))
    cmfmc = ntuple(p -> arrays[p], 6)
    air_mass = ntuple(p -> arrays[6 + p], 6)
    cell_areas = ntuple(p -> arrays[12 + p], 6)
    Nc_x, Nc_y = size(cell_areas[1])
    halos = ntuple(6) do p
        size(cell_areas[p]) == (Nc_x, Nc_y) || throw(DimensionMismatch(
            "Cubed-sphere CMFMC panels must share one interior shape; got $(size(cell_areas[p])) " *
            "for panel $p and $((Nc_x, Nc_y)) for panel 1"))
        Hp_x = div(size(air_mass[p], 1) - Nc_x, 2)
        Hp_y = div(size(air_mass[p], 2) - Nc_y, 2)
        Hp_x == Hp_y || throw(ArgumentError(
            "Cubed-sphere CMFMC air-mass halos must be symmetric; got ($(Hp_x), $(Hp_y))"))
        Hp_x
    end
    if backend isa KernelAbstractions.CPU
        return reduce(max, ntuple(p -> _cmfmc_host_max_cfl(cmfmc[p], air_mass[p],
                                                            cell_areas[p], FT(dt), halos[p]), 6);
                      init = zero(FT))
    end
    worst = KernelAbstractions.allocate(backend, FT, Nc_x, Nc_y, 6)
    kernel = _cmfmc_cs_column_cfl_kernel!(backend, (16, 16))
    for p in 1:6
        kernel(worst, cmfmc[p], air_mass[p], cell_areas[p], FT(dt), halos[p],
               size(air_mass[p], 3), p; ndrange = (Nc_x, Nc_y))
    end
    return mapreduce(identity, _nan_max, worst; init = zero(FT))
end

# Safety ceiling for the CFL-derived sub-step count. If met data is
# pathologically inconsistent (e.g. `cmfmc` in kg/m²/s but `air_mass`
# accidentally in units that make `bmass` tiny — a common unit-scale
# bug), the naive formula can demand millions of sub-steps and make
# the runtime appear to hang. Cap at a production-reasonable 1024
# (typical CATRINE dt=1800s produces 5-15 sub-steps in deep
# convection) and error with an actionable message above that.
const _CMFMC_N_SUB_MAX = 1024

# When the positivity clamp is enabled (`CMFMCConvection(clamp=true)`), the clamp
# absorbs CFL overshoot, so we do NOT need the CFL-stable sub-step count (which can
# be many thousands for strong convection). Cap the sub-step count at this modest
# value: the bulk of the column (low CFL) is integrated accurately, and the rare
# high-CFL cells are kept stable by the clamp + conserved by the column rescale.
const _CMFMC_CLAMP_N_SUB_CAP = 48

"""
    _get_or_compute_n_sub!(ws, cmfmc, air_mass, cell_metrics, dt) -> Int

Return the cached CFL sub-step count, recomputing from the CMFMC
field if the cache is stale (first call after a window advance).

CFL rule:

    n_sub = max(1, ceil(max_over_grid(cmfmc · dt / bmass) / cfl_safety))

with `cfl_safety = 0.5`. Cached on `ws.cached_n_sub[]` alongside
`ws.cache_valid[]`; `invalidate_cmfmc_cache!(ws)` sets the sentinel
false so the next call re-scans.
"""
function _get_or_compute_n_sub!(ws::CMFMCWorkspace,
                                 cmfmc,
                                 air_mass,
                                 cell_metrics,
                                 dt::Real;
                                 allow_clamp::Bool = false)
    # Recompute when the cache is stale OR when the clamp mode differs from the
    # cached decision — a clamped call caps at 48, an unclamped call must apply
    # the CFL ceiling/throw, so the two must not share a cached n_sub.
    if !ws.cache_valid[] || ws.cached_clamp[] != allow_clamp
        worst = _cmfmc_max_cfl(cmfmc, air_mass, cell_metrics, dt)
        isfinite(worst) || throw(ArgumentError(
            "CMFMCConvection CFL scan found a non-finite cmfmc·dt/bmass ratio ($(worst)); " *
            "the window's `cmfmc` likely contains NaN or Inf. Check the transport binary."))
        cfl_safety = typeof(worst)(0.5)
        # Compare in floating point before converting: a huge finite ratio
        # would overflow `Int`.
        n_float = worst / cfl_safety
        if allow_clamp
            n_sub = n_float > _CMFMC_CLAMP_N_SUB_CAP ? _CMFMC_CLAMP_N_SUB_CAP :
                    max(1, ceil(Int, n_float))
        elseif n_float > _CMFMC_N_SUB_MAX
            throw(ArgumentError(
                "CMFMCConvection CFL sub-step count $(ceil(n_float)) exceeds " *
                "safety ceiling $(_CMFMC_N_SUB_MAX). Worst local " *
                "cmfmc·dt/bmass ratio = $(worst). Check that " *
                "`forcing.cmfmc` is in kg/m²/s on the same basis as " *
                "`state.air_mass`, and that `air_mass` is in kg per " *
                "cell (NOT kg/m²). Use a smaller `dt` if the ratio " *
                "is physically realistic (sustained CFL > $(cfl_safety * _CMFMC_N_SUB_MAX) is unusual), " *
                "or enable the positivity clamp via `CMFMCConvection(clamp=true)`."
            ))
        else
            n_sub = max(1, ceil(Int, n_float))
        end
        ws.cached_n_sub[] = n_sub
        ws.cached_clamp[] = allow_clamp
        ws.cache_valid[] = true
    end
    return ws.cached_n_sub[]
end

"""
    _cmfmc_cs_column!(tracers_raw, ledger_carry, air_mass, cmfmc, dtrain, cell_areas,
                      cloud_base, qc_scratch, i, j, Nz, Nt, dt, Hp, Val(has_dtrain),
                      Val(do_clamp))

One CMFMC convection substep of interior column `(i, j)` of one cubed-sphere
panel, all `Nt` packed tracers. The six-panel kernel
`_cmfmc_cs_panels_column_kernel!` selects that panel's arrays.
"""
@inline function _cmfmc_cs_column!(tracers_raw, ledger_carry, air_mass, cmfmc, dtrain, cell_areas,
                                   cloud_base, qc_scratch, i, j, Nz, Nt, dt, Hp,
                                   ::Val{has_dtrain}, ::Val{do_clamp}) where {has_dtrain, do_clamp}
    FT = eltype(tracers_raw)
    tiny = _cmfmc_tiny(FT)
    ii = i + Hp
    jj = j + Hp
    cell_area = FT(cell_areas[i, j])
    # The clamped variant rescales the column instead (not ledgered).
    ledgered = !do_clamp &&
        _cmfmc_conserving_column(cmfmc[i, j, 1], cell_area, Nz, tiny, air_mass, ii, jj)

    @inbounds for t_idx in 1:Nt
        cldbase_k = _cmfmc_cloud_base(cloud_base, cmfmc, i, j, Nz, tiny)

        if cldbase_k == 0
            continue
        end
        column = view(tracers_raw, ii, jj, :, t_idx)
        before = ledgered ? _tm5_column_sum(column, 1, Nz, 1) : (zero(FT), zero(FT))

        # Clamp+rescale (do_clamp): record the WHOLE-column tracer mass before
        # convection. After the (clamped) update the column is rescaled by
        # m_before/m_after, restoring column mass exactly while keeping the
        # profile continuous (a single uniform factor — no jump at the cloud
        # base). do_clamp=false compiles this away.
        m_before = zero(FT)
        if do_clamp
            for k in 1:Nz
                m_before += tracers_raw[ii, jj, k, t_idx]
            end
        end

        # Well-mixed sub-cloud, kg/m² accumulator; the cloud-base layer takes
        # its exchange in Pass 2 (see the LL kernel for the derivation).
        cb_inflow = false
        qc_inflow = zero(FT)
        if cldbase_k < Nz
            m_cb = air_mass[ii, jj, cldbase_k]
            q_cldbase = m_cb > tiny ? tracers_raw[ii, jj, cldbase_k, t_idx] / m_cb : zero(FT)
            cmfmc_at_cldbase = cmfmc[i, j, cldbase_k + 1]
            if cmfmc_at_cldbase > tiny
                qb_num     = zero(FT); qb_comp    = zero(FT)
                mb_pa      = zero(FT); mb_pa_comp = zero(FT)
                for k in (cldbase_k + 1):Nz
                    m_k = air_mass[ii, jj, k]
                    q_k = m_k > tiny ? tracers_raw[ii, jj, k, t_idx] / m_k : zero(FT)
                    m_k_pa = m_k / cell_area
                    qb_num, qb_comp    = _kahan_add(qb_num, qb_comp, q_k * m_k_pa)
                    mb_pa,  mb_pa_comp = _kahan_add(mb_pa,  mb_pa_comp, m_k_pa)
                end
                if mb_pa > zero(FT)
                    qb = qb_num / mb_pa
                    qc_mixed = (mb_pa * qb + cmfmc_at_cldbase * q_cldbase * dt) /
                               (mb_pa + cmfmc_at_cldbase * dt)
                    for k in (cldbase_k + 1):Nz
                        tracers_raw[ii, jj, k, t_idx] = qc_mixed * air_mass[ii, jj, k]
                    end
                    cb_inflow = true
                    qc_inflow = qc_mixed
                end
            end
        end

        # Pass 1: GCHP-style guard — see LL kernel above for the
        # `entrn ≥ 0 .and. cmout > tiny` rationale and the
        # deliberate omission of the non-conservative `Q+DELQ<0` clamp.
        qc_below = zero(FT)

        for k in Nz:-1:1
            m_k = air_mass[ii, jj, k]
            q_k = m_k > tiny ? tracers_raw[ii, jj, k, t_idx] / m_k : zero(FT)

            cmfmc_bot = k < Nz ? cmfmc[i, j, k + 1] : zero(FT)
            cmfmc_top = cmfmc[i, j, k]
            dtrain_k = has_dtrain ? dtrain[i, j, k] : zero(FT)

            cmout = cmfmc_top + dtrain_k
            entrn = cmout - cmfmc_bot

            # The updraft enters the cloud base with the mixed sub-cloud air.
            if cb_inflow && k == cldbase_k
                qc_below = qc_inflow
            end
            if entrn >= zero(FT) && cmout > tiny
                qc, _qc_scav = _cmfmc_updraft_mix(qc_below, q_k,
                                                  cmfmc_bot, entrn, cmout, tiny)
            else
                qc = qc_below
            end
            qc_scratch[ii, jj, k] = qc
            qc_below = qc
        end

        # Pass 2: conservative interface-flux divergence over the cloud
        # (k = 1 … cldbase). See the LL kernel for the full derivation —
        # Φ(k) = cmfmc[k]·(qc[k] − q_env_orig(k−1)), update by Φ(k+1) − Φ(k),
        # the cloud-base bottom edge carries the sub-cloud exchange
        # Φ = cmfmc·(qc_inflow − q_cldbase). Telescopes to exact
        # column-mass conservation. With do_clamp, q_new<0 is clamped to 0
        # (GCHP positivity) and conservation is restored by the whole-column
        # rescale below.
        q_env_above = zero(FT)

        for k in 1:cldbase_k
            m_k = air_mass[ii, jj, k]
            q_k = m_k > tiny ? tracers_raw[ii, jj, k, t_idx] / m_k : zero(FT)
            bmass = m_k / cell_area

            phi_top = cmfmc[i, j, k] * (qc_scratch[ii, jj, k] - q_env_above)
            phi_bot = k < cldbase_k ?
                cmfmc[i, j, k + 1] * (qc_scratch[ii, jj, k + 1] - q_k) :
                (cb_inflow ? cmfmc[i, j, k + 1] * (qc_inflow - q_k) : zero(FT))

            q_new = bmass > tiny ? q_k + (dt / bmass) * (phi_bot - phi_top) : q_k
            if do_clamp && q_new < zero(FT)
                q_new = zero(FT)
            end
            q_env_above = q_k
            tracers_raw[ii, jj, k, t_idx] = q_new * m_k
        end

        if ledgered
            carry = _tm5_restore_column_mass!(column, 1, Nz, 1, before,
                                              _load_ledger_carry(ledger_carry, FT, i, j, t_idx))
            _store_ledger_carry!(ledger_carry, carry, i, j, t_idx)
        end

        # Clamp+rescale: restore the whole-column tracer mass with a single
        # uniform factor (keeps the profile continuous; positivity preserved
        # since the factor is positive and clamped cells are already 0).
        if do_clamp
            m_after = zero(FT)
            for k in 1:Nz
                m_after += tracers_raw[ii, jj, k, t_idx]
            end
            # Guard only against an unusable (non-positive) denominator — NOT the
            # CMFMC `tiny`, which is a mass-flux threshold, not a tracer-mass one
            # (a low-abundance tracer's column can be positive but ≪ tiny, and
            # must still be rescaled to conserve).
            if m_after > zero(FT)
                f = m_before / m_after
                for k in 1:Nz
                    tracers_raw[ii, jj, k, t_idx] *= f
                end
            end
        end
    end
    return nothing
end

# Workgroup tiles (i, j) of the six-panel launch; a backend extension selects
# its tile. The tile changes no result: every column runs alone.
const _CMFMC_CS_WORKGROUP = (16, 16)
const _CMFMC_CS_WORKGROUP_CUDA = (32, 4)

@inline _cmfmc_cs_workgroupsize(_backend) = _CMFMC_CS_WORKGROUP

"""
Six-panel column kernel: every array argument
is a six-panel tuple (`ledger_carry` and `cloud_base` tuples of panels or of
`nothing`s), the third index selects the panel, and each column runs
`_cmfmc_cs_column!`.
"""
@kernel function _cmfmc_cs_panels_column_kernel!(tracers_raw, ledger_carry, @Const(air_mass),
                                                 @Const(cmfmc), @Const(dtrain),
                                                 @Const(cell_areas), cloud_base, qc_scratch,
                                                 Nz::Int, Nt::Int, dt, Hp::Int,
                                                 has_dtrain::Val, do_clamp::Val)
    i, j, p = @index(Global, NTuple)
    _cmfmc_cs_column!(select_panel(tracers_raw, p), select_panel(ledger_carry, p),
                      select_panel(air_mass, p), select_panel(cmfmc, p), select_panel(dtrain, p),
                      select_panel(cell_areas, p), select_panel(cloud_base, p),
                      select_panel(qc_scratch, p), i, j, Nz, Nt, dt, Hp, has_dtrain, do_clamp)
end

# =========================================================================
# Cloud base (top-down layer index; 0 = no updraft in the column).
# =========================================================================

# Without an archived base: the lowest layer with updraft inflow through its
# bottom edge, i.e. the largest k with |cmfmc[k+1]| > tiny (GCHP scans
# `DO K = 1, NLAY` from the surface, convection_mod.F90:625).
@inline function _cmfmc_cloud_base(::Nothing, cmfmc, i, j, Nz, tiny)
    for k in Nz:-1:1
        abs(cmfmc[i, j, k + 1]) > tiny && return k
    end
    return 0
end

# GEOS-Chem's cloud base from the met forcing (lowest layer with DQRCU > 0),
# used whenever the column carries any updraft flux.
@inline function _cmfmc_cloud_base(cloud_base::AbstractMatrix, cmfmc, i, j, Nz, tiny)
    _cmfmc_cloud_base(nothing, cmfmc, i, j, Nz, tiny) == 0 && return 0
    return clamp(unsafe_trunc(Int, cloud_base[i, j]), 1, Nz)
end

# =========================================================================
# Main kernel — one thread per (i, j) column.
# =========================================================================

@kernel function _cmfmc_column_kernel!(
    tracers_raw,                 # (Nx, Ny, Nz, Nt), modified in place
    ledger_carry,                # (Nx, Ny, Nt) column ledger carry, or nothing
    @Const(air_mass),            # (Nx, Ny, Nz)
    @Const(cmfmc),               # (Nx, Ny, Nz+1) at interfaces
    @Const(dtrain),              # (Nx, Ny, Nz) at centers (may be zeros for Tiedtke fallback)
    @Const(cell_areas_y),        # (Ny,)
    qc_scratch,                  # (Nx, Ny, Nz) — workspace
    Nz::Int,
    Nt::Int,
    dt,
    ::Val{has_dtrain}           # compile-time branch for Tiedtke fallback
) where has_dtrain
    i, j = @index(Global, NTuple)

    FT = eltype(tracers_raw)
    tiny = _cmfmc_tiny(FT)
    cell_area_j = FT(cell_areas_y[j])
    # Column mass ledger: see `_cmfmc_conserving_column`.
    ledgered = _cmfmc_conserving_column(cmfmc[i, j, 1], cell_area_j, Nz, tiny, air_mass, i, j)

    @inbounds for t_idx in 1:Nt

        # ── Pass 0: cloud-base detection (see `_cmfmc_cloud_base`) ──
        cldbase_k = _cmfmc_cloud_base(nothing, cmfmc, i, j, Nz, tiny)

        if cldbase_k == 0
            # No active convection in this column — nothing to do.
            continue
        end
        column = view(tracers_raw, i, j, :, t_idx)
        before = ledgered ? _tm5_column_sum(column, 1, Nz, 1) : (zero(FT), zero(FT))

        # ── Well-mixed sub-cloud layer (GCHP convection_mod.F90:742-782) ──
        # Before Pass 1, uniformise the environment below cloud base so
        # the updraft entrains a well-mixed column. "Below cloud base"
        # = larger k in our orientation = layers (cldbase_k+1):Nz.
        #
        # The mass-weighted mixing formula needs `mb` and `cmfmc·dt` in
        # the SAME units (kg/m²) so the two terms in the denominator
        # are commensurable. We accumulate `mb_pa` in kg/m² by
        # dividing each layer's per-cell mass by `cell_area_j`.
        #
        # The cloud-base layer is left as it is here, as in GEOS-Chem: the
        # updraft (Pass 1) enters it with `qc_mixed` and entrains it as it
        # was, and Pass 2 gives it the sub-cloud exchange through its bottom
        # edge, `cmfmc·dt·(qc_mixed − q_cldbase)` (GEOS-Chem's `T1 + T4`,
        # convection_mod.F90:991-999). That is the mass the layers below lose,
        # `mb_pa·(qb − qc_mixed)`, so the column is conserved. (Giving the
        # layer the exchange here, before the updraft entrains it, counts the
        # inflow twice in that layer and can drive it negative.)
        cb_inflow = false
        qc_inflow = zero(FT)
        if cldbase_k < Nz
            m_cb = air_mass[i, j, cldbase_k]
            q_cldbase = m_cb > tiny ?
                tracers_raw[i, j, cldbase_k, t_idx] / m_cb : zero(FT)
            cmfmc_at_cldbase = cmfmc[i, j, cldbase_k + 1]
            if cmfmc_at_cldbase > tiny
                qb_num = zero(FT); qb_comp = zero(FT)
                mb_pa  = zero(FT); mb_pa_comp = zero(FT)
                for k in (cldbase_k + 1):Nz
                    m_k = air_mass[i, j, k]
                    q_k = m_k > tiny ? tracers_raw[i, j, k, t_idx] / m_k : zero(FT)
                    m_k_pa = m_k / cell_area_j
                    qb_num, qb_comp     = _kahan_add(qb_num, qb_comp, q_k * m_k_pa)
                    mb_pa,  mb_pa_comp  = _kahan_add(mb_pa,  mb_pa_comp, m_k_pa)
                end
                if mb_pa > zero(FT)
                    qb = qb_num / mb_pa
                    qc_mixed = (mb_pa * qb + cmfmc_at_cldbase * q_cldbase * dt) /
                               (mb_pa + cmfmc_at_cldbase * dt)
                    for k in (cldbase_k + 1):Nz
                        tracers_raw[i, j, k, t_idx] = qc_mixed * air_mass[i, j, k]
                    end
                    cb_inflow = true
                    qc_inflow = qc_mixed
                end
            end
        end

        # ── Pass 1: updraft concentration, bottom-to-top (Nz → 1) ──
        # The updraft rises from the surface upward. In our convention,
        # "rising" = decreasing k. At the base (k=Nz), no updraft from
        # below, so we start with qc_below = 0.
        #
        # With sub-cloud inflow the updraft enters the cloud base with the
        # mixed sub-cloud air (`QC = QC_mixed`, convection_mod.F90:776).
        #
        # Match GCHP `convection_mod.F90:917`: only update qc when
        # `entrn ≥ 0 .and. cmout > tiny`; otherwise keep qc unchanged.
        # We do NOT add the GCHP `Q + DELQ < 0 → DELQ = -Q(K)` clamp
        # (convection_mod.F90:1001-1004) because that clamp is
        # non-conservative and breaks linearity in q, which the
        # adjoint path requires. Negativity is the global mass fixer's
        # responsibility.
        qc_below = zero(FT)

        for k in Nz:-1:1
            m_k = air_mass[i, j, k]
            q_k = m_k > tiny ? tracers_raw[i, j, k, t_idx] / m_k : zero(FT)

            cmfmc_bot = k < Nz ? cmfmc[i, j, k + 1] : zero(FT)   # from below
            cmfmc_top = cmfmc[i, j, k]                            # going up
            dtrain_k  = has_dtrain ? dtrain[i, j, k] : zero(FT)

            cmout = cmfmc_top + dtrain_k
            entrn = cmout - cmfmc_bot

            if cb_inflow && k == cldbase_k
                qc_below = qc_inflow
            end
            if entrn >= zero(FT) && cmout > tiny
                qc, _qc_scav = _cmfmc_updraft_mix(qc_below, q_k,
                                                   cmfmc_bot, entrn, cmout, tiny)
            else
                qc = qc_below
            end
            qc_scratch[i, j, k] = qc
            qc_below = qc
        end

        # ── Pass 2: conservative interface-flux divergence over the cloud ──
        # The GCHP 4-term level balance (convection_mod.F90:991-999) is a flux
        # divergence. Define ONE net upward tracer flux per interface,
        #   Φ(k) = cmfmc[k] · (qc[k] − q_env_orig(k−1)),
        # (in-cloud updraft up minus compensating subsidence down) and update
        # each layer by Φ(k+1) − Φ(k). Every interior interface flux then appears
        # once with each sign, so the column sum telescopes to zero — exact
        # (machine-precision) conservation, the GCHP scheme written in true
        # flux form. dtrain enters only through `cmout`/`qc` in Pass 1 (matching
        # GCHP, whose T-terms use CMFMC, not CMOUT); there is no separate dtrain
        # tendency term. Pass 2 runs over the cloud (k = 1 … cldbase); the
        # layers below are settled by the sub-cloud step. Through the
        # cloud-base bottom edge the updraft brings `qc_inflow` and the
        # subsidence takes the cloud-base air down,
        #   Φ(cldbase+1) = cmfmc[cldbase+1] · (qc_inflow − q_cldbase)
        # (GEOS-Chem's T1 + T4), the mass the sub-cloud layers gave up; Φ = 0
        # without sub-cloud inflow. `q_env_above` carries the PRE-tendency environment
        # value of the layer above; cmfmc[1] = 0 at the TOA, so the k=1 top flux
        # vanishes. The deliberate non-conservative GCHP clamp (Q+DELQ<0 → −Q,
        # convection_mod.F90:1002-1004) is omitted to keep this exactly
        # conservative and the adjoint linear.
        q_env_above = zero(FT)

        for k in 1:cldbase_k
            m_k = air_mass[i, j, k]
            q_k = m_k > tiny ? tracers_raw[i, j, k, t_idx] / m_k : zero(FT)
            bmass = m_k / cell_area_j

            phi_top = cmfmc[i, j, k] * (qc_scratch[i, j, k] - q_env_above)
            phi_bot = k < cldbase_k ?
                cmfmc[i, j, k + 1] * (qc_scratch[i, j, k + 1] - q_k) :
                (cb_inflow ? cmfmc[i, j, k + 1] * (qc_inflow - q_k) : zero(FT))

            q_new = bmass > tiny ? q_k + (dt / bmass) * (phi_bot - phi_top) : q_k
            q_env_above = q_k     # PRE-tendency env value, for next level's Φ
            tracers_raw[i, j, k, t_idx] = q_new * m_k
        end

        # Column mass ledger: return the rounding residual of the per-layer
        # writes, keeping the sub-ulp remainder as the column's carry.
        if ledgered
            carry = _tm5_restore_column_mass!(column, 1, Nz, 1, before,
                                              _load_ledger_carry(ledger_carry, FT, i, j, t_idx))
            _store_ledger_carry!(ledger_carry, carry, i, j, t_idx)
        end
    end
end

@kernel function _cmfmc_faceindexed_column_kernel!(
    tracers_raw,                 # (ncells, Nz, Nt), modified in place
    ledger_carry,                # (ncells, Nt) column ledger carry, or nothing
    @Const(air_mass),            # (ncells, Nz)
    @Const(cmfmc),               # (ncells, Nz+1) at interfaces
    @Const(dtrain),              # (ncells, Nz) at centers
    @Const(cell_areas),          # (ncells,)
    qc_scratch,                  # (ncells, Nz) — workspace
    Nz::Int,
    Nt::Int,
    dt,
    ::Val{has_dtrain}
) where has_dtrain
    c = @index(Global, Linear)

    FT = eltype(tracers_raw)
    tiny = _cmfmc_tiny(FT)
    cell_area = FT(cell_areas[c])
    # Column mass ledger: see `_cmfmc_conserving_column`.
    ledgered = _cmfmc_conserving_column(cmfmc[c, 1], cell_area, Nz, tiny, air_mass, c)

    @inbounds for t_idx in 1:Nt
        # Cloud base = largest k with `|cmfmc[k+1]| > tiny` (lowest
        # altitude with non-zero updraft inflow). See LL kernel above
        # for the GCHP convention reference (convection_mod.F90:625).
        cldbase_k = 0
        for k in Nz:-1:1
            cmfmc_bot_k = cmfmc[c, k + 1]
            if abs(cmfmc_bot_k) > tiny
                cldbase_k = k
                break
            end
        end

        if cldbase_k == 0
            continue
        end
        column = view(tracers_raw, c, :, t_idx)
        before = ledgered ? _tm5_column_sum(column, 1, Nz, 1) : (zero(FT), zero(FT))

        # Well-mixed sub-cloud, kg/m² accumulator; the cloud-base layer takes
        # its exchange in Pass 2 (see the LL kernel for the derivation).
        cb_inflow = false
        qc_inflow = zero(FT)
        if cldbase_k < Nz
            m_cb = air_mass[c, cldbase_k]
            q_cldbase = m_cb > tiny ? tracers_raw[c, cldbase_k, t_idx] / m_cb : zero(FT)
            cmfmc_at_cldbase = cmfmc[c, cldbase_k + 1]
            if cmfmc_at_cldbase > tiny
                qb_num     = zero(FT); qb_comp    = zero(FT)
                mb_pa      = zero(FT); mb_pa_comp = zero(FT)
                for k in (cldbase_k + 1):Nz
                    m_k = air_mass[c, k]
                    q_k = m_k > tiny ? tracers_raw[c, k, t_idx] / m_k : zero(FT)
                    m_k_pa = m_k / cell_area
                    qb_num, qb_comp    = _kahan_add(qb_num, qb_comp, q_k * m_k_pa)
                    mb_pa,  mb_pa_comp = _kahan_add(mb_pa,  mb_pa_comp, m_k_pa)
                end
                if mb_pa > zero(FT)
                    qb = qb_num / mb_pa
                    qc_mixed = (mb_pa * qb + cmfmc_at_cldbase * q_cldbase * dt) /
                               (mb_pa + cmfmc_at_cldbase * dt)
                    for k in (cldbase_k + 1):Nz
                        tracers_raw[c, k, t_idx] = qc_mixed * air_mass[c, k]
                    end
                    cb_inflow = true
                    qc_inflow = qc_mixed
                end
            end
        end

        # Pass 1: GCHP-style guard — see LL kernel above for the
        # `entrn ≥ 0 .and. cmout > tiny` rationale and the
        # deliberate omission of the non-conservative `Q+DELQ<0` clamp.
        qc_below = zero(FT)

        for k in Nz:-1:1
            m_k = air_mass[c, k]
            q_k = m_k > tiny ? tracers_raw[c, k, t_idx] / m_k : zero(FT)

            cmfmc_bot = k < Nz ? cmfmc[c, k + 1] : zero(FT)
            cmfmc_top = cmfmc[c, k]
            dtrain_k = has_dtrain ? dtrain[c, k] : zero(FT)

            cmout = cmfmc_top + dtrain_k
            entrn = cmout - cmfmc_bot

            # The updraft enters the cloud base with the mixed sub-cloud air.
            if cb_inflow && k == cldbase_k
                qc_below = qc_inflow
            end
            if entrn >= zero(FT) && cmout > tiny
                qc, _qc_scav = _cmfmc_updraft_mix(qc_below, q_k,
                                                  cmfmc_bot, entrn, cmout, tiny)
            else
                qc = qc_below
            end
            qc_scratch[c, k] = qc
            qc_below = qc
        end

        # Pass 2: conservative interface-flux divergence over the cloud
        # (k = 1 … cldbase). See the LL kernel for the full derivation —
        # Φ(k) = cmfmc[k]·(qc[k] − q_env_orig(k−1)), update by Φ(k+1) − Φ(k),
        # the cloud-base bottom edge carries the sub-cloud exchange
        # Φ = cmfmc·(qc_inflow − q_cldbase). Telescopes to exact
        # column-mass conservation.
        q_env_above = zero(FT)

        for k in 1:cldbase_k
            m_k = air_mass[c, k]
            q_k = m_k > tiny ? tracers_raw[c, k, t_idx] / m_k : zero(FT)
            bmass = m_k / cell_area

            phi_top = cmfmc[c, k] * (qc_scratch[c, k] - q_env_above)
            phi_bot = k < cldbase_k ?
                cmfmc[c, k + 1] * (qc_scratch[c, k + 1] - q_k) :
                (cb_inflow ? cmfmc[c, k + 1] * (qc_inflow - q_k) : zero(FT))

            q_new = bmass > tiny ? q_k + (dt / bmass) * (phi_bot - phi_top) : q_k
            q_env_above = q_k
            tracers_raw[c, k, t_idx] = q_new * m_k
        end

        if ledgered
            carry = _tm5_restore_column_mass!(column, 1, Nz, 1, before,
                                              _load_ledger_carry(ledger_carry, FT, c, t_idx))
            _store_ledger_carry!(ledger_carry, carry, c, t_idx)
        end
    end
end
