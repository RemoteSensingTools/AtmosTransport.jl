# ---------------------------------------------------------------------------
# Cubed-sphere panel halo exchange for src
#
# Fills halo regions of six-panel fields, NTuple{6} of 3-D `(x, y, z)` or packed
# 4-D `(x, y, z, tracer)` arrays of any array type, with extended horizontal
# dimensions (Nc + 2*Hp) × (Nc + 2*Hp) per panel. Interior data lives at
# indices [Hp+1:Hp+Nc, Hp+1:Hp+Nc, ...].
#
# Edge convention:
#   1 = North (top,    j = Nc)
#   2 = South (bottom, j = 1)
#   3 = East  (right,  i = Nc)
#   4 = West  (left,   i = 1)
#
# Orientation codes (from PanelConnectivity):
#   0 = aligned  → along-edge same direction
#   2 = reversed → along-edge reversed
#
# References:
#   Putman & Lin (2007) — FV3 cubed-sphere grid connectivity
#   Martin et al. (2022, GMD) — GCHP panel exchange
# ---------------------------------------------------------------------------

using KernelAbstractions: get_backend
using ...Architectures: AbstractPointOp, Fused, Sequence, select_panel
import ...Architectures: index_space, apply_point!, bound_context, launch!

# ---------------------------------------------------------------------------
# Edge indexing helpers
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Corner fill — FV3 tp_core.F90 rotation formulas
# ---------------------------------------------------------------------------

"""
    _set_corner_cells!(q, di, dj, k, Nc, Hp, N, dir)

Fill all 4 corner cells at offset `(di, dj)` within each `Hp × Hp` corner block.

`dir = 1` for X-sweep (rotates Y-edge halos into corners).
`dir = 2` for Y-sweep (rotates X-edge halos into corners).

Formulas translated from FV3 `tp_core.F90` via `src/Grids/halo_exchange.jl`.
"""
@inline function _set_corner_cells!(q, di::Int, dj::Int, k::Int,
                                     Nc::Int, Hp::Int, N::Int, dir::Int)
    oi_sw = Hp + 1 - di;  oj_sw = Hp + 1 - dj
    oi_se = Hp + Nc + di; oj_se = Hp + 1 - dj
    oi_ne = Hp + Nc + di; oj_ne = Hp + Nc + dj
    oi_nw = Hp + 1 - di;  oj_nw = Hp + Nc + dj

    @inbounds if dir == 1
        # X-direction: rotate Y-edge halos into corners
        si, sj = corner_source_ij(oi_sw, oj_sw, Nc, Hp, N, dir)
        q[oi_sw, oj_sw, k] = q[si, sj, k]
        si, sj = corner_source_ij(oi_se, oj_se, Nc, Hp, N, dir)
        q[oi_se, oj_se, k] = q[si, sj, k]
        si, sj = corner_source_ij(oi_ne, oj_ne, Nc, Hp, N, dir)
        q[oi_ne, oj_ne, k] = q[si, sj, k]
        si, sj = corner_source_ij(oi_nw, oj_nw, Nc, Hp, N, dir)
        q[oi_nw, oj_nw, k] = q[si, sj, k]
    else
        # Y-direction: rotate X-edge halos into corners
        si, sj = corner_source_ij(oi_sw, oj_sw, Nc, Hp, N, dir)
        q[oi_sw, oj_sw, k] = q[si, sj, k]
        si, sj = corner_source_ij(oi_se, oj_se, Nc, Hp, N, dir)
        q[oi_se, oj_se, k] = q[si, sj, k]
        si, sj = corner_source_ij(oi_ne, oj_ne, Nc, Hp, N, dir)
        q[oi_ne, oj_ne, k] = q[si, sj, k]
        si, sj = corner_source_ij(oi_nw, oj_nw, Nc, Hp, N, dir)
        q[oi_nw, oj_nw, k] = q[si, sj, k]
    end
    return nothing
end

@inline function _set_corner_cells!(q::AbstractArray{<:Any, 4}, di::Int, dj::Int,
                                     k::Int, t::Int, Nc::Int, Hp::Int,
                                     N::Int, dir::Int)
    oi_sw = Hp + 1 - di;  oj_sw = Hp + 1 - dj
    oi_se = Hp + Nc + di; oj_se = Hp + 1 - dj
    oi_ne = Hp + Nc + di; oj_ne = Hp + Nc + dj
    oi_nw = Hp + 1 - di;  oj_nw = Hp + Nc + dj

    @inbounds if dir == 1
        si, sj = corner_source_ij(oi_sw, oj_sw, Nc, Hp, N, dir)
        q[oi_sw, oj_sw, k, t] = q[si, sj, k, t]
        si, sj = corner_source_ij(oi_se, oj_se, Nc, Hp, N, dir)
        q[oi_se, oj_se, k, t] = q[si, sj, k, t]
        si, sj = corner_source_ij(oi_ne, oj_ne, Nc, Hp, N, dir)
        q[oi_ne, oj_ne, k, t] = q[si, sj, k, t]
        si, sj = corner_source_ij(oi_nw, oj_nw, Nc, Hp, N, dir)
        q[oi_nw, oj_nw, k, t] = q[si, sj, k, t]
    else
        si, sj = corner_source_ij(oi_sw, oj_sw, Nc, Hp, N, dir)
        q[oi_sw, oj_sw, k, t] = q[si, sj, k, t]
        si, sj = corner_source_ij(oi_se, oj_se, Nc, Hp, N, dir)
        q[oi_se, oj_se, k, t] = q[si, sj, k, t]
        si, sj = corner_source_ij(oi_ne, oj_ne, Nc, Hp, N, dir)
        q[oi_ne, oj_ne, k, t] = q[si, sj, k, t]
        si, sj = corner_source_ij(oi_nw, oj_nw, Nc, Hp, N, dir)
        q[oi_nw, oj_nw, k, t] = q[si, sj, k, t]
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Halo fill as point operations (src/Architectures.jl)
#
# Each operation's body is written once. `launch!` runs it as loops on the host
# and, on a device, as the backend's `fusion_policy` says: one kernel for all 24
# panel edges and one for all 6 panels' corners by default (CUDA), or one launch
# per edge and per panel corner with its panel arrays bound (Metal); either way
# one synchronization follows. Edge fills write only halo cells and read only
# interior cells, so they are independent; corner fills read the edge halos,
# so they follow in a `Sequence`.
# ---------------------------------------------------------------------------

# Operations are built on the host, where their panel and edge numbers are
# checked: inside a kernel `select_panel` maps every panel number outside 1:5 to
# panel 6, and the edge index helpers map every edge number outside 1:3 to West.
_check_halo_panel(p::Int) =
    p in 1:6 || throw(ArgumentError("cubed-sphere panel number must be in 1:6; got $p"))
_check_halo_edge(e::Int) =
    e in 1:4 || throw(ArgumentError("cubed-sphere panel edge number must be in 1:4; got $e"))

"""
Fill the halo of edge `e` of panel `p` from the interior of panel `neighbor`,
whose matching edge is `reciprocal`; `flip` reverses the along-edge index.
"""
struct EdgeHaloFill <: AbstractPointOp
    p::Int
    e::Int
    neighbor::Int
    reciprocal::Int
    flip::Bool
    function EdgeHaloFill(p::Int, e::Int, neighbor::Int, reciprocal::Int, flip::Bool)
        _check_halo_panel(p); _check_halo_panel(neighbor)
        _check_halo_edge(e);  _check_halo_edge(reciprocal)
        return new(p, e, neighbor, reciprocal, flip)
    end
end

function EdgeHaloFill(conn::PanelConnectivity, p::Int, e::Int)
    _check_halo_panel(p); _check_halo_edge(e)
    nb = conn.neighbors[p][e]
    return EdgeHaloFill(p, e, nb.panel, reciprocal_edge(conn, p, e), nb.orientation >= 2)
end

# Indices: along-edge `s`, depth `d`, then the field's trailing dimensions.
index_space(::EdgeHaloFill, ctx) =
    (ctx.Nc, ctx.Hp, Base.tail(Base.tail(size(ctx.panels[1])))...)

# Run by itself (host loops, or a separate launch under `SeparateLaunches`) the two
# panel arrays are looked up once per edge (`bound_context`); in the
# fused device launch they are selected per work item.
bound_context(op::EdgeHaloFill, ctx) = merge(ctx, (dst = ctx.panels[op.p], src = ctx.panels[op.neighbor]))
@inline _edge_dst(op::EdgeHaloFill, ctx) = hasproperty(ctx, :dst) ? ctx.dst : select_panel(ctx.panels, op.p)
@inline _edge_src(op::EdgeHaloFill, ctx) = hasproperty(ctx, :src) ? ctx.src : select_panel(ctx.panels, op.neighbor)

@inline function apply_point!(op::EdgeHaloFill, ctx, s, d, K...)
    (; Nc, Hp) = ctx
    s_src = op.flip ? (Nc + 1 - s) : s
    i_src, j_src = edge_interior_ij(op.reciprocal, d, s_src, Nc, Hp)
    i_dst, j_dst = edge_halo_ij(op.e, d, s, Nc, Hp)
    @inbounds _edge_dst(op, ctx)[i_dst, j_dst, K...] = _edge_src(op, ctx)[i_src, j_src, K...]
    return nothing
end

"""Rotate the corner halo cells of panel `p` for sweep direction `dir` (1 = X, 2 = Y)."""
struct CornerHaloFill <: AbstractPointOp
    p::Int
    dir::Int
    function CornerHaloFill(p::Int, dir::Int)
        _check_halo_panel(p)
        dir in (1, 2) || throw(ArgumentError("corner fill sweep direction must be 1 (X) or 2 (Y); got $dir"))
        return new(p, dir)
    end
end

# Indices: corner offsets `di`, `dj`, then the field's trailing dimensions.
index_space(::CornerHaloFill, ctx) =
    (ctx.Hp, ctx.Hp, Base.tail(Base.tail(size(ctx.panels[1])))...)

bound_context(op::CornerHaloFill, ctx) = merge(ctx, (q = ctx.panels[op.p],))
@inline _corner_panel(op::CornerHaloFill, ctx) = hasproperty(ctx, :q) ? ctx.q : select_panel(ctx.panels, op.p)

@inline function apply_point!(op::CornerHaloFill, ctx, di, dj, K...)
    (; Nc, Hp) = ctx
    _set_corner_cells!(_corner_panel(op, ctx), di, dj, K..., Nc, Hp, Nc + 2 * Hp, op.dir)
    return nothing
end

_edge_halo_fills(conn::PanelConnectivity) =
    Fused(ntuple(slot -> EdgeHaloFill(conn, (slot - 1) ÷ 4 + 1, (slot - 1) % 4 + 1), Val(24)))

_corner_halo_fills(dir::Int) = Fused(ntuple(p -> CornerHaloFill(p, dir), 6))

function _halo_context(panels::NTuple{6}, mesh::CubedSphereMesh)
    Nc, Hp = mesh.Nc, mesh.Hp
    Hp <= Nc || throw(ArgumentError(
        "cubed-sphere halo width Hp = $Hp exceeds the panel size Nc = $Nc"))
    size(panels[1], 1) == size(panels[1], 2) == Nc + 2Hp &&
        all(q -> size(q) == size(panels[1]), panels) || throw(DimensionMismatch(
        "cubed-sphere halo fill expects six panels of $(Nc + 2Hp) × $(Nc + 2Hp) cells " *
        "(Nc = $Nc, Hp = $Hp) and equal trailing dimensions; got $(map(size, panels))"))
    return (; panels, Nc, Hp)
end

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

"""
    fill_panel_halos!(panels::NTuple{6}, mesh::CubedSphereMesh; dir=0, sync=true)

Fill halo regions of a 6-panel cubed-sphere field by copying interior data
from neighboring panels with correct edge-to-edge orientation mapping.

Each `panels[p]` must be `(Nc + 2Hp) × (Nc + 2Hp) × ...` (3-D fields or packed
`(x, y, z, tracer)` storage) with interior at `[Hp+1:Hp+Nc, Hp+1:Hp+Nc, ...]`.

If `dir` is 1 or 2, corner fill is performed for the given sweep direction
(1=X, 2=Y) using the FV3 tp_core rotation formulas.

On a GPU with the default fusion policy (CUDA) this is one launch for all panel
edges, a second for the corners when `dir` is 1 or 2, and one synchronization;
on Metal the 24 edges and 6 corner blocks are launched one by one with their
panel arrays bound, then synchronized once. With `sync = false` a device fill
is only queued (later work on the same queue sees its result).
"""
function fill_panel_halos!(panels::NTuple{6, A},
                           mesh::CubedSphereMesh;
                           dir::Int = 0, sync::Bool = true) where {A <: AbstractArray}
    ctx = _halo_context(panels, mesh)
    mesh.Hp == 0 && return nothing
    edges = _edge_halo_fills(mesh.connectivity)
    backend = get_backend(panels[1])
    if dir in (1, 2)
        launch!(Sequence(edges, _corner_halo_fills(dir)), ctx, backend; sync)
    else
        launch!(edges, ctx, backend; sync)
    end
    return nothing
end

"""
    copy_corners!(panels, mesh, dir)

Standalone corner fill for 6-panel fields. Rotates corner halo cells
according to sweep direction `dir` (1 = X-sweep, 2 = Y-sweep); with `Hp > 0`
any other `dir` throws an `ArgumentError`.
"""
function copy_corners!(panels::NTuple{6}, mesh::CubedSphereMesh, dir::Int)
    ctx = _halo_context(panels, mesh)
    mesh.Hp == 0 && return nothing
    launch!(_corner_halo_fills(dir), ctx, get_backend(panels[1]))
    return nothing
end

packed_halo_workgroup(backend, FT, Nc) = nothing

# The inverse of corner_source_ij. In coordinates normal and parallel to the
# edge, the same rotation handles both sweeps. An edge cell can supply both
# ends when Nc < 2Hp. Only the thread that owns that edge cell writes them.
@inline function _store_rotated!(q, x, y, dir, value, K...)
    i, j = dir == 1 ? (x, y) : (y, x)
    @inbounds q[i, j, K...] = value
    return nothing
end

@inline function _write_halo!(op, panels, s, d, n, h, dir, K...)
    src = select_panel(panels, op.neighbor)
    dst = select_panel(panels, op.p)
    a, b = edge_interior_ij(op.reciprocal, d, op.flip ? n + 1 - s : s, n, h)
    x, y = edge_halo_ij(op.e, d, s, n, h)
    @inbounds value = src[a, b, K...]
    @inbounds dst[x, y, K...] = value
    # Only west/east edges feed X corners and only north/south feed Y.
    (op.e >= 3) == (dir == 1) || return nothing
    u, v = dir == 1 ? (x, y) : (y, x)
    reflected = n + 2h + 1 - u
    if v <= 2h
        i, j = u <= h ? (2h + 1 - v, u) : (n + v, reflected)
        _store_rotated!(dst, i, j, dir, value, K...)
    end
    if v > n
        i, j = u <= h ? (v - n, reflected) : (2 * (n + h) + 1 - v, u)
        _store_rotated!(dst, i, j, dir, value, K...)
    end
    return nothing
end

struct PackedHaloEdge <: AbstractPointOp
    edge::EdgeHaloFill
end

index_space(::PackedHaloEdge, ctx) = (ctx.Nc, ctx.Hp, size(ctx.mass[1], 3), size(ctx.panels[1], 4) + 1)

@inline function apply_point!(op::PackedHaloEdge, ctx, s, d, k, t)
    if t == 1
        _write_halo!(op.edge, ctx.mass, s, d, ctx.Nc, ctx.Hp, ctx.dir, k)
    else
        _write_halo!(op.edge, ctx.panels, s, d, ctx.Nc, ctx.Hp, ctx.dir, k, t - 1)
    end
    return nothing
end

# Keep adjacent threads writing adjacent i indices on all four sides. The
# last launch dimension selects a panel edge using Fused's static slot tree.
@kernel function _packed_halo_kernel!(edges, ctx, n, h, nz)
    a, b, slot = @index(Global, NTuple)
    z = (a - 1) % Int32
    if (slot - 1) % 4 >= 2
        s, d = divrem(z, h)
    else
        d, s = divrem(z, n)
    end
    t, k = divrem((b - 1) % Int32, nz)
    apply_point!(edges, ctx, Int(s) + 1, Int(d) + 1, Int(k) + 1, Int(t) + 1, slot)
end

function _launch_packed_halos!(r, m, mesh, dir, block, sync)
    ctx = merge(_halo_context(r, mesh), (; mass = m, dir))
    _halo_context(m, mesh)
    ops = Fused(map(PackedHaloEdge, _edge_halo_fills(mesh.connectivity).ops))
    nz = size(m[1], 3)
    extent = (mesh.Nc * mesh.Hp, nz * (size(r[1], 4) + 1), 24)
    launch!(_packed_halo_kernel!, get_backend(r[1]), block, extent, ops, ctx,
            Int32(mesh.Nc), Int32(mesh.Hp), Int32(nz); sync)
    return nothing
end

function _try_packed_halos!(r, m, mesh, dir, sync)
    packed_cs_kernels() || return false
    mesh.Hp > 0 && ndims(r[1]) == 4 && ndims(m[1]) == 3 || return false
    nz = size(m[1], 3)
    nz == size(r[1], 3) && nz > 0 && nz <= typemax(Int32) ÷ (size(r[1], 4) + 1) || return false
    mesh.Nc <= typemax(Int32) ÷ mesh.Hp || return false
    backend = get_backend(r[1])
    block = packed_halo_workgroup(backend, eltype(r[1]), mesh.Nc)
    isnothing(block) && return false
    backend == get_backend(m[1]) || return false
    SectionTimer.@section :cs_halo_packed _launch_packed_halos!(r, m, mesh, dir, block, sync)
    return true
end

export fill_panel_halos!, copy_corners!
