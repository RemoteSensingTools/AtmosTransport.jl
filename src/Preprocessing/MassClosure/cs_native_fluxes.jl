# CS preprocessing: native FV3 CS mass fluxes → dry v4 face-staggered fluxes, FV3-style pressure-fixer cm.
# Split from cs_transport_helpers.jl (refactor phase 4); included by Preprocessing.jl in this order.

# ---------------------------------------------------------------------------
# Native FV3 cubed-sphere mass fluxes (GEOS MFXC/MFYC) → v4 face-staggered
# fluxes on the dry-air basis.
#
# Staggering. FV3 stores the x mass flux of cell (i, j) on its WEST face and
# the y mass flux on its SOUTH face, positive towards +i / +j: the dycore
# declares `mfx(is:ie+1, js:je)` (`model/dyn_core.F90:222-223`) and updates
# `delp(i,j)` with `fx(i,j) - fx(i+1,j) + fy(i,j) - fy(i,j+1)`
# (`model/sw_core.F90:1056-1057`; geoschem/GFDL_atmos_cubed_sphere at 643f3c4),
# and GEOS exports `mfx(isc:iec, ...)`, the west faces only
# (`FV_StateMod.F90:3095-3111`; geoschem/FVdycoreCubed_GridComp at 348620f).
# The east face `iec+1` of a panel is the west or south face of the
# neighbouring panel, which GEOS's own vertical-flux diagnostic fetches by
# halo exchange (`FV_StateMod.F90:3152-3174`).
#
# Basis. MFXC/MFYC are fluxes of the total air mass the dycore carries in
# `delp`; the export applies no humidity factor
# (`DynCore_GridCompMod.F90:4334-4338` at 348620f). GCHP's standard (MAPL2)
# `GCHPctmEnv_GridCompMod.F90` converts them to dry air with
# `MFX * (1 - SPHU0)` since 14.8.1 (PR #577, `CORRECT_MASS_FLUX_FOR_HUMIDITY`,
# default 1); the 14.8.1 MAPL3 file still divides. "Dry" means vapour-free:
# condensate stays in, as in GCHP.
#
# Evidence, measurements (column residuals by cell class, seam tests, the
# stratospheric OMEGA check) and open questions:
# docs/resources/developer_notes/GEOS_NATIVE_MASS_FLUX_CONVENTION_2026-12-19.md;
# script: scripts/diagnostics/geos_native_flux_residuals.jl.
# ---------------------------------------------------------------------------

"""
    AbstractFaceHumidityRule

Rule for the specific humidity `q̂` of a horizontal flux face, used to convert
a total-air mass flux to dry air, `F_dry = (1 − q̂) F_total`. Each rule maps
the window-mean humidity of the cell whose west/south face stores the flux
(`own`) and of the cell on the other side of that face (`other`) to `q̂`
(`face_specific_humidity`). Both cells are window means of the two
endpoints, the time treatment of `moist_to_dry_cmfmc!`.
"""
abstract type AbstractFaceHumidityRule end

"""
    CenteredFaceHumidity <: AbstractFaceHumidityRule

Default: `q̂` is the arithmetic mean of the two cells that share the face,
across panel seams too. The same two-point face rule as the ERA5 dry-basis
conversion (`apply_dry_basis_native!`).
"""
struct CenteredFaceHumidity <: AbstractFaceHumidityRule end

"""
    GCHPCellFaceHumidity <: AbstractFaceHumidityRule

GCHP's spatial rule: `q̂` is the humidity of the cell whose west/south face
stores the flux, as GCHP's standard `GCHPctmEnv_GridCompMod.F90` (since
14.8.1) multiplies `MFX` by `1 − SPHU0` of the same array element. GCHP takes `SPHU0` at the start of its transport
step; this rule keeps the window mean of the two endpoints, so it differs
from `CenteredFaceHumidity` only in where the humidity is taken.
"""
struct GCHPCellFaceHumidity <: AbstractFaceHumidityRule end

"""Face humidity from the storing cell (`own`) and the cell across the face (`other`)."""
@inline face_specific_humidity(::CenteredFaceHumidity, own, other) = middle(own, other)
@inline face_specific_humidity(::GCHPCellFaceHumidity, own, _other) = own

"""Configuration and header tag of a face-humidity rule."""
face_humidity_tag(::CenteredFaceHumidity) = "centered"
face_humidity_tag(::GCHPCellFaceHumidity) = "gchp_cell"

@inline _window_mean_humidity(q, q_next, i, j, k) = middle(q[i, j, k], q_next[i, j, k])

# Cell of the neighbouring panel that touches position `s` of edge `e` of
# panel `p`; the along-edge reversal follows `conn`, as for the edge faces.
@inline function _cs_cell_across_edge(conn::PanelConnectivity, p::Int, e::Int,
                                      s::Int, Nc::Int)
    ne = conn.neighbors[p][e]
    t = ne.orientation == 0 ? s : Nc + 1 - s
    i, j = cs_edge_cell(reciprocal_edge(conn, p, e), t, Nc)
    return ne.panel, i, j
end

"""
    cs_total_air_fluxes_to_dry!(am_native, bm_native, qv, qv_next, rule, conn) -> nothing

Convert native FV3 cubed-sphere total-air mass fluxes to dry air in place,
`F_dry = (1 − q̂) F_total`, with `q̂` from `rule::AbstractFaceHumidityRule`.
`am_native[p][i, j, k]` is the flux through the west face of cell `(i, j)`
and `bm_native[p][i, j, k]` through its south face (`geos_native_to_face_flux!`);
for `i = 1` (`j = 1`) the cell across the face lies on the panel across the
west (south) seam of `conn`. `qv` and `qv_next` are the specific humidities
[kg/kg] at the window's two endpoints; each cell enters as their mean.

Applied to the native-resolution fluxes before they are staggered, coarsened
or balanced, so each panel's east/north edge faces, copied from the
neighbour's west/south faces, carry the converted values.
"""
function cs_total_air_fluxes_to_dry!(am::NTuple{CS_PANEL_COUNT, Array{FT, 3}},
                                     bm::NTuple{CS_PANEL_COUNT, Array{FT, 3}},
                                     qv::NTuple{CS_PANEL_COUNT, Array{FT, 3}},
                                     qv_next::NTuple{CS_PANEL_COUNT, Array{FT, 3}},
                                     rule::AbstractFaceHumidityRule,
                                     conn::PanelConnectivity) where {FT}
    Nc, _, Nz = size(am[1])
    @inbounds for p in 1:CS_PANEL_COUNT, k in 1:Nz, j in 1:Nc, i in 1:Nc
        own = _window_mean_humidity(qv[p], qv_next[p], i, j, k)
        pw, iw, jw = i > 1 ? (p, i - 1, j) : _cs_cell_across_edge(conn, p, EDGE_WEST, j, Nc)
        west = _window_mean_humidity(qv[pw], qv_next[pw], iw, jw, k)
        am[p][i, j, k] *= one(FT) - face_specific_humidity(rule, own, west)
        ps, is, js = j > 1 ? (p, i, j - 1) : _cs_cell_across_edge(conn, p, EDGE_SOUTH, i, Nc)
        south = _window_mean_humidity(qv[ps], qv_next[ps], is, js, k)
        bm[p][i, j, k] *= one(FT) - face_specific_humidity(rule, own, south)
    end
    return nothing
end

"""
    geos_native_to_face_flux!(am_v4, bm_v4, am_native, bm_native, conn, Nc, Nz, scale)

Lay native FV3 cubed-sphere mass fluxes (GEOS `MFXC`/`MFYC`) out as v4
face-staggered arrays.

FV3 semantic: `MFXC[i, j, k]` is the flux through the **west face** of cell
`(i, j, k)`, positive towards `+i`; `MFYC[i, j, k]` through its **south face**,
positive towards `+j` (FV3 `sw_core.F90`, GEOS `FV_StateMod.F90`; see the
header of this file). In v4, `am[i, j, k]` is the flux through face `i`
(`i = 1` the panel's west edge, `i = Nc + 1` its east edge), so

    am_v4[i, j, k] = MFXC[i, j, k] * scale     for i = 1..Nc
    bm_v4[i, j, k] = MFYC[i, j, k] * scale     for j = 1..Nc

The east edge `am_v4[Nc + 1, :, :]` and north edge `bm_v4[:, Nc + 1, :]`
are not in the panel's own arrays: they are the west or south faces of the
neighbouring panel, taken with the rotation, along-edge reversal and sign of
`conn` (`_fill_cs_east_north_edge_faces!`).

`scale` is multiplied into every face value (typically `dt_factor / g` for
unit conversion to the v4 binary's `kg per substep`).
"""
function geos_native_to_face_flux!(
        am_v4::NTuple{CS_PANEL_COUNT, Array{FT, 3}},
        bm_v4::NTuple{CS_PANEL_COUNT, Array{FT, 3}},
        am_native::NTuple{CS_PANEL_COUNT, Array{FT, 3}},
        bm_native::NTuple{CS_PANEL_COUNT, Array{FT, 3}},
        conn::PanelConnectivity, Nc::Int, Nz::Int, scale::FT) where {FT}
    # 1. Each panel's own west/south faces: am[1..Nc, j, k], bm[i, 1..Nc, k].
    @inbounds for p in 1:CS_PANEL_COUNT
        ap, an = am_v4[p], am_native[p]
        bp, bn = bm_v4[p], bm_native[p]
        for k in 1:Nz, j in 1:Nc, i in 1:Nc
            ap[i, j, k] = an[i, j, k] * scale
            bp[i, j, k] = bn[i, j, k] * scale
        end
    end
    # 2. East/north edge faces from the neighbouring panel's west/south faces.
    _fill_cs_east_north_edge_faces!(am_v4, bm_v4, conn, Nc, Nz)
    return nothing
end

"""
    _fill_cs_east_north_edge_faces!(am, bm, conn, Nc, Nz)

For every panel `p`, set the EAST edge (`am[p][Nc + 1, :, :]`) and NORTH edge
(`bm[p][:, Nc + 1, :]`) from the same physical face on the neighbouring panel,
which FV3 stores as that panel's west or south face. The face location, the
along-edge reversal and the sign (`seam_mirror_sign`) come from `conn`; the
west/south faces are never written.

Every seam of the FV3 (GEOS native) connectivity joins an east/north edge to
a west/south edge; a connectivity that joins two east/north edges (the
gnomonic one) has no FV3 storage layout and is rejected.
"""
function _fill_cs_east_north_edge_faces!(
        am::NTuple{CS_PANEL_COUNT, Array{FT, 3}},
        bm::NTuple{CS_PANEL_COUNT, Array{FT, 3}},
        conn::PanelConnectivity, Nc::Int, Nz::Int) where {FT}
    @inbounds for p in 1:CS_PANEL_COUNT, e in (EDGE_EAST, EDGE_NORTH)
        ne = conn.neighbors[p][e]
        q  = ne.panel
        eq = reciprocal_edge(conn, p, e)
        eq in (EDGE_WEST, EDGE_SOUTH) || throw(ArgumentError(
            "FV3 native fluxes need every east/north panel edge to meet a west/south " *
            "edge; this connectivity joins panel $p edge $e to panel $q edge $eq"))
        msign = seam_mirror_sign(e, eq, FT)
        for s in 1:Nc
            t = ne.orientation == 0 ? s : Nc + 1 - s
            src_dir, src_i, src_j = cs_edge_face_location(eq, t, Nc)
            dst_dir, dst_i, dst_j = cs_edge_face_location(e, s, Nc)
            src = src_dir == 1 ? am[q] : bm[q]
            dst = dst_dir == 1 ? am[p] : bm[p]
            for k in 1:Nz
                dst[dst_i, dst_j, k] = msign * src[src_i, src_j, k]
            end
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# FV3-style pressure-fixer cm for native GEOS sources.
# ---------------------------------------------------------------------------

"""
    compute_cs_cm_pressure_fixer!(cm_panels, am_v4, bm_v4, ΔB, Nc, Nz)

Diagnose the vertical mass flux `cm` from the column horizontal flux
convergence using FV3's pressure-fixer rule:

    pit[i,j]      = Σ_k (am[i,j,k] − am[i+1,j,k] + bm[i,j,k] − bm[i,j+1,k])
    cm[i,j,1]     = 0
    cm[i,j,k+1]   = cm[i,j,k] + (am[i,j,k] − am[i+1,j,k] + bm[i,j,k] − bm[i,j+1,k])
                              − ΔB[k] · pit[i,j]

Σ ΔB[k] = 1 by construction of a hybrid sigma-pressure coordinate, so
`cm[Nz+1] = 0` exactly: the surface no-flux boundary condition is enforced
without any per-cell residual redistribution. This is the same formulation
used by the historical GEOS-FP CS forward runner (commit `76fa489`,
`compute_cm_panel_cpu!`) and matches GFDL FV3's discrete continuity.

Use this on native-source paths (GEOS-IT, GEOS-FP) where dry-mass
horizontal flux divergence is NOT closed by `m_next − m_cur` per cell
(vertical moisture transport contributes). For sources where the closure
DOES hold by construction (Poisson-balanced spectral → CS), use
`diagnose_cs_cm!` instead — it derives `cm` from `(am, bm, dm)` directly.
"""
function compute_cs_cm_pressure_fixer!(cm_panels::NTuple{CS_PANEL_COUNT, Array{FT, 3}},
                                       am_v4::NTuple{CS_PANEL_COUNT, Array{FT, 3}},
                                       bm_v4::NTuple{CS_PANEL_COUNT, Array{FT, 3}},
                                       ΔB::AbstractVector,
                                       Nc::Int, Nz::Int) where {FT}
    @assert length(ΔB) == Nz "ΔB must have one entry per layer (length=$(Nz))"
    @inbounds for p in 1:CS_PANEL_COUNT
        am = am_v4[p]; bm = bm_v4[p]; cm = cm_panels[p]
        for j in 1:Nc, i in 1:Nc
            pit = cs_column_convergence(am, bm, i, j, Nz)
            cm[i, j, 1] = zero(FT)
            acc = zero(FT)
            for k in 1:Nz
                conv_k = (am[i, j, k] - am[i + 1, j, k]) +
                         (bm[i, j, k] - bm[i, j + 1, k])
                acc += conv_k - FT(ΔB[k]) * pit
                cm[i, j, k + 1] = acc
            end
        end
    end
    return nothing
end

# `@propagate_inbounds`: the callers' `@inbounds` loops cover this sum, as
# they did when it was written inline.
"""Sum native horizontal convergence in ascending level order and the flux element type."""
Base.@propagate_inbounds function cs_column_convergence(am::AbstractArray{FT,3}, bm, i, j, Nz) where FT
    pit = zero(FT)
    for k in 1:Nz
        pit += (am[i, j, k] - am[i + 1, j, k]) +
               (bm[i, j, k] - bm[i, j + 1, k])
    end
    return pit
end
