abstract type AbstractCSCourant end

"""
    CombinedCourant()

Keep the original step counts and check the combined outgoing air budget.
"""
struct CombinedCourant <: AbstractCSCourant end

"""
    SweepCourant(limit = DEFAULT_POSITIVITY_CFL_LIMIT)

Select one step count per window for split cubed-sphere advection.

Bound the fraction of each donor's dry air exported by an individual sweep.
See the advection manual for the first and last step inequalities.
"""
struct SweepCourant <: AbstractCSCourant
    limit::Float64
    function SweepCourant(limit = DEFAULT_POSITIVITY_CFL_LIMIT)
        limit isa Real && !(limit isa Bool) && 0 < Float64(limit) <= DEFAULT_POSITIVITY_CFL_LIMIT ||
            throw(ArgumentError("sweep Courant limit must be in (0, $DEFAULT_POSITIVITY_CFL_LIMIT]"))
        new(limit)
    end
end

function _sweep_edges(mesh, am, bm)
    conn, n = mesh.connectivity, mesh.Nc
    FT = eltype(first(am))
    for (p, e) in canonical_seams(conn)
        q = conn.neighbors[p][e].panel
        u = reciprocal_edge(conn, p, e)
        _, _, rev, _ = cs_panel_edge_seam(conn, q, u)
        a = (cs_seam_axis(e) == 1 ? am : bm)[p]
        b = (cs_seam_axis(u) == 1 ? am : bm)[q]
        sign = seam_mirror_sign(e, u, FT)
        for s in 1:n
            i, j = cs_seam_face_index(e, s, n)
            x, y = cs_seam_face_index(u, rev ? n+1-s : s, n)
            all(k -> a[i,j,k] == sign * b[x,y,k], axes(a, 3)) ||
                throw(ArgumentError("inconsistent cubed-sphere seam at panel $p edge $e"))
        end
    end
    return ntuple(6) do p
        ntuple(4) do e
            id, _, _, lower = cs_panel_edge_seam(conn, p, e)
            (id, cs_seam_axis(lower))
        end
    end
end

# Interior faces first, then canonical seam transfers in seam order.
@inline function _sweep_faces(i, j, k, n, a, b, c, edges)
    l, r = a[i,j,k], -a[i+1,j,k]
    d, u = b[i,j,k], -b[i,j+1,k]
    z = zero(l)
    e1 = i == 1 ? EDGE_WEST : i == n ? EDGE_EAST : 0
    e2 = j == 1 ? EDGE_SOUTH : j == n ? EDGE_NORTH : 0
    o1, t1 = e1 == 0 ? (0, 0) : edges[e1]
    o2, t2 = e2 == 0 ? (0, 0) : edges[e2]
    f1, f2 = i == 1 ? l : r, j == 1 ? d : u
    if o2 < o1
        t1, t2 = t2, t1
        f1, f2 = f2, f1
    end
    X = (i == 1 ? z : l, i == n ? z : r, t1 == 1 ? f1 : z, t2 == 1 ? f2 : z)
    Y = (j == 1 ? z : d, j == n ? z : u, t1 == 2 ? f1 : z, t2 == 2 ? f2 : z)
    return X, Y, (c[i,j,k], -c[i,j,k+1], z, z)
end

@inline _outgoing_air(x) = max(-x, zero(x))

# Budget per archived half sweep in Float64, then check the rounded output.
@inline function _step_demand(m, faces, old, limit)
    x, y, z = map(f -> map(Float64, f), faces)
    dx, dy, dz = sum(x), sum(y), sum(z)
    delta = 2 * (dx + dy + dz)
    start = Float64(m)
    stop = start + old * delta
    min(start, stop) > 0 || throw(ArgumentError("nonpositive predicted dry air"))
    function bound(f, prior)
        need = sum(_outgoing_air, f) / limit - prior
        return max(need / start, (need + delta) / stop)
    end
    # Repeated directions have equal exports. Only the smaller prefix binds.
    return old * max(bound(x, min(0.0, delta - dx)),
                     bound(y, min(dx, delta - dx - dy)),
                     bound(z, min(dx + dy, dx + dy + dz)))
end

@inline function _sweep_replay(m, faces, steps, endpoint)
    x, y, z = faces
    peak = zero(m)
    for _ in 1:steps
        for f in (x, y, z, z, y, x)
            peak = max(peak, sum(_outgoing_air, f) / m)
            m = (((m + f[1]) + f[2]) + f[3]) + f[4]
            m > 0 || throw(ArgumentError("nonpositive dry air in split sweep"))
        end
    end
    return peak, abs(m / endpoint - one(m))
end

function _sweep_maximum(f::F, fields, edges, initial) where F
    n, _, nz = size(fields.m[1])
    partial = fill(initial, 6 * nz)
    Threads.@threads for t in eachindex(partial)
        p, k = mod1(t, 6), cld(t, 6)
        a, b, c = fields.am[p], fields.bm[p], fields.cm[p]
        worst = initial
        for j in 1:n, i in 1:n
            faces = _sweep_faces(i, j, k, n, a, b, c, edges[p])
            worst = max.(worst, f(fields.m[p][i,j,k], faces, fields.target[p][i,j,k]))
        end
        partial[t] = worst
    end
    return reduce((x, y) -> max.(x, y), partial)
end

function _reschedule_window!(::CombinedCourant, w, edges, old)
    diag = verify_substep_positivity_cs!(w.m, w.am, w.bm, w.cm; m_next = w.target)
    diag.ok || throw(ArgumentError("input exceeds combined Courant limit"))
    return old, diag.ratio
end

function _reschedule_window!(policy::SweepCourant, w, edges, old)
    FT = eltype(first(w.m))
    # Leave room for rounding in the estimate. Audit the actual stored amounts.
    limit = policy.limit - min(1e-4, policy.limit / 1000)
    demand = _sweep_maximum(w, edges, 0.0) do m, faces, _
        _step_demand(m, faces, old, limit)
    end
    isfinite(demand) && demand <= DEFAULT_MAX_STEPS_PER_WINDOW ||
        throw(ArgumentError("invalid or excessive sweep step demand $demand"))
    steps = max(1, ceil(Int, demand))
    factor = FT(old) / FT(steps)
    for panels in (w.am, w.bm, w.cm), panel in panels
        panel .*= factor
    end
    peak, drift = _sweep_maximum(w, edges, (zero(FT), zero(FT))) do m, faces, endpoint
        _sweep_replay(m, faces, steps, endpoint)
    end
    peak <= policy.limit || throw(ArgumentError("sweep Courant limit exceeded ($peak)"))
    # Sequential arithmetic accumulates rounding over 6n sweeps. The standard
    # independent continuity check is also applied at its original tolerance.
    drift <= 10 * replay_tolerance(FT) ||
        throw(ArgumentError("split sweep replay missed the endpoint ($drift)"))
    return steps, peak
end

# The input is a read-only mapping. Copy just the three sections that change.
function _courant_window(reader, win)
    function panels(section, writable = false)
        values = section_view(reader, win, section)
        shape = section_shape(reader.header, section)
        a = reshape(writable ? copy(values) : values, shape..., 6)
        return ntuple(p -> selectdim(a, 4, p), 6)
    end
    m, dm = panels(:m), panels(:dm)
    target = map((x, d) -> x .+ d, m, dm)
    cm = panels(:cm, true)
    for p in 1:6
        for field in (m[p], target[p])
            all(x -> isfinite(x) && x > 0, field) ||
                throw(ArgumentError("invalid dry-air endpoint in window $win"))
        end
        all(iszero, selectdim(cm[p], 3, 1)) && all(iszero, selectdim(cm[p], 3, size(cm[p], 3))) ||
            throw(ArgumentError("nonzero vertical boundary flux in window $win"))
    end
    return (; m, am = panels(:am, true), bm = panels(:bm, true), cm, target)
end

_courant_header(::CombinedCourant, h, steps, peak) = h.raw_header

function _courant_header(policy::SweepCourant, h, steps, peak)
    header = copy(h.raw_header)
    # The source wind and closure certificates refer to the unscaled amounts.
    header["source_certificates"] = Dict(k => pop!(header, k)
                                        for k in collect(keys(header)) if is_certificate_key(k))
    merge!(header, unavailable_fidelity_header())
    header["source_steps_per_window_by_window"] = h.steps_per_window_by_window
    header["runtime_substep_contract"] = "split_sweep_schedule"
    header["sweep_courant_limit"] = policy.limit
    header["sweep_courant_max"] = peak
    header["adaptive_substeps"] = true
    header["write_replay_check"] = true
    return set_transport_header_steps_per_window_schedule!(header, steps)
end

function _write_courant_binary(io, reader, policy, ::Type{FT}) where FT
    h = reader.header
    h.geometry isa CubedSphereBinaryGeometry && h.geometry.npanel == 6 &&
        h.geometry.Nc >= 2 && h.n_geometry_elems == 0 && h.mass_basis === :dry &&
        h.air_mass_sampling === :window_start_endpoint && h.flux_sampling === :window_constant &&
        h.flux_kind === :substep_mass_amount && :dm in h.payload_sections &&
        delta_semantics(reader) === :forward_window_endpoint_difference &&
        !any(s -> s in h.payload_sections, (:dam, :dbm, :dcm)) &&
        get(h.raw_header, "runtime_substep_contract", nothing) == "binary_schedule" ||
        throw(ArgumentError("expected a dry cubed-sphere binary_schedule with constant substep amounts and dm"))
    mesh = CubedSphereMesh(; Nc = h.geometry.Nc, Hp = 0, FT,
                          definition = mesh_definition(reader), radius = FT(h.planet_radius_m))
    steps = similar(h.steps_per_window_by_window)
    peak = 0.0
    seek(io, h.header_bytes)
    scratch = ReplayScratch((mesh.Nc, mesh.Nc, h.nlevel))
    for win in eachindex(steps)
        w = _courant_window(reader, win)
        old = h.steps_per_window_by_window[win]
        edges = _sweep_edges(mesh, w.am, w.bm)
        steps[win], ratio = _reschedule_window!(policy, w, edges, old)
        peak = max(peak, ratio)
        verify_write_replay_cs!(w.m, w.am, w.bm, w.cm, w.target, steps[win], replay_tolerance(FT),
                                win; replay_scratch = scratch)
        for section in h.payload_sections
            if section in (:am, :bm, :cm)
                for panel in getproperty(w, section)
                    write(io, panel)
                end
            else
                write(io, section_view(reader, win, section))
            end
        end
    end
    header = _courant_header(policy, h, steps, peak)
    seekstart(io)
    write_padded_header!(io, header, h.header_bytes)
    return (; steps, peak)
end

"""
    reschedule_cs_binary(input, output, policy = CombinedCourant())

Write a separate cubed-sphere binary with a checked step schedule.

`CombinedCourant()` verifies the archived budget and preserves its schedule.
`SweepCourant()` rescales the three face-transfer sections and checks the
X Y Z Z Y X sequence. The output requires split PPM and window air resets.
Return the step counts and largest export fraction. Refuse existing outputs.
"""
function reschedule_cs_binary(input::AbstractString, output::AbstractString,
                              policy::AbstractCSCourant = CombinedCourant())
    (ispath(output) || islink(output)) && throw(ArgumentError("output already exists: $output"))
    reader = TransportBinaryReader(String(input))
    try
        FT = eltype(reader.data)
        tmp, io = open_atomic_staging(output)
        try
            result = _write_courant_binary(io, reader, policy, FT)
            close(io)
            close(TransportBinaryReader(tmp; FT))
            # Publish without replacing a file created by a concurrent writer.
            hardlink(tmp, output)
            return result
        finally
            isopen(io) && close(io)
            abandon_atomic_staging(tmp)
        end
    finally
        close(reader)
    end
end
