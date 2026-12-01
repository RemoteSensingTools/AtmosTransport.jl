#!/usr/bin/env julia
# Experimental second stage for existing ERA5 cubed-sphere transport archives.
using AtmosTransport
using ArgParse
using AtmosTransport.Grids: build_cs_global_face_table, panel_cell_center_lonlat
using AtmosTransport.MetDrivers: TransportBinaryReader, load_grid, section_view, section_shape,
    write_padded_header!, surface_pressure_basis
using AtmosTransport.Parameters: STANDARD_GRAVITY, STANDARD_PRESSURE, normal_gravity, WGS84LevelGravity,
    DEFAULT_POSITIVITY_CFL_LIMIT
using AtmosTransport.Preprocessing.MassClosure: cs_face_corners, cs_cell_face_degree, CSPoissonScratch,
    balance_cs_column_mass_fluxes!, diagnose_balanced_cs_cm!, sync_cs_mirrors!, column_weights
using AtmosTransport.Preprocessing.CubedSphereTarget: fill_cs_window_mass_tendency!,
    verify_cs_window_contract!, replay_tolerance
const BF = AtmosTransport.MetDrivers.BinaryFormat
const PP = AtmosTransport.Preprocessing

function level_heights(mode, h)
    mode == "latitude" && return zeros(h.nlevel)
    if mode == "pressure-altitude"
        # Reference isothermal atmosphere; finite midpoint even for a zero top pressure.
        p = h.A_ifc .+ STANDARD_PRESSURE .* h.B_ifc
        return -7000 .* log.(((p[1:end-1] .+ p[2:end]) ./ 2) ./ STANDARD_PRESSURE)
    end
    return parse.(Float64, split(read(mode, String)))
end

function gravity_factors(mesh, faces, law)
    heights = law.heights_m
    cell = ntuple(6) do panel
        _, lat = panel_cell_center_lonlat(mesh, panel)
        [STANDARD_GRAVITY / normal_gravity(lat[i,j], z)
         for i in axes(lat,1), j in axes(lat,2), z in heights]
    end
    face_lat = map(1:faces.nf) do f
        a, b = cs_face_corners(mesh, faces, f)
        mid = a .+ b
        asind(mid[3] / sqrt(sum(abs2, mid)))
    end
    face = [STANDARD_GRAVITY / normal_gravity(lat, z) for lat in face_lat, z in heights]
    return cell, face
end

function scale_faces!(am, bm, ft, factors)
    for k in axes(factors, 2), f in 1:ft.nf
        panel = ft.face_dir[f] == 1 ? am[ft.face_panel[f]] : bm[ft.face_panel[f]]
        panel[ft.face_idx_i[f], ft.face_idx_j[f], k] *= factors[f,k]
    end
    sync_cs_mirrors!(am, bm, ft, size(factors,2))
end

function pin_endpoint!(m, factors, target)
    inventory = sum(eachindex(m)) do p
        sum(i -> Float64(m[p][i]) * factors[p][i], eachindex(m[p]))
    end
    target = something(target, inventory)
    ratio = target / inventory
    for p in eachindex(m)
        @. m[p] = m[p] * factors[p] * ratio
        all(x -> isfinite(x) && x > 0, m[p]) || error("invalid adjusted layer mass")
    end
    return target, ratio
end

function panels(reader, w, section)
    block = reshape(section_view(reader, w, section), section_shape(reader.header, section)..., 6)
    return ntuple(p -> copy(selectdim(block, ndims(block), p)), 6)
end

function transform!(io, reader, mode, target)
    h = reader.header
    raw = copy(h.raw_header)
    h.format_version == 4 && h.geometry isa BF.CubedSphereBinaryGeometry && h.mass_basis == :dry &&
        get(raw, "transport_gravity", "constant") == "constant" &&
        raw["flux_kind"] == "substep_mass_amount" && raw["flux_sampling"] == "window_constant" &&
        raw["delta_semantics"] == "forward_window_endpoint_difference" &&
        :dm in h.payload_sections && h.n_geometry_elems == 0 ||
        throw(ArgumentError("requires fixed-gravity v4 dry CS substep amounts with forward mass deltas"))
    # This experiment holds the archived physics forcing fixed. Time derivatives
    # of an advection flux would instead need their own transformation.
    isempty(intersect(h.payload_sections, [:dam, :dbm, :dcm, :dhflux])) ||
        throw(ArgumentError("flux tendency sections are unsupported"))
    grid = load_grid(reader; FT=Float64, Hp=0)
    mesh = grid.horizontal
    ft = build_cs_global_face_table(mesh.Nc, mesh.connectivity)
    degree, scratch = cs_cell_face_degree(ft), CSPoissonScratch(ft.nc)
    law = WGS84LevelGravity(level_heights(mode, h))
    length(law.heights_m) == h.nlevel || error("expected $(h.nlevel) layer heights")
    cell, face = gravity_factors(mesh, ft, law)
    weights = column_weights(:hybrid_mass, h.B_ifc)
    FT = eltype(reader.data)
    raw["surface_pressure_basis"] = BF.transport_surface_pressure_basis_label(surface_pressure_basis(reader))
    raw["transport_gravity"] = "wgs84_level"
    raw["gravity_level_heights_m"] = law.heights_m
    raw["gravity_height_source"] = mode in ("latitude", "pressure-altitude") ? mode : "supplied_profile"
    raw["gravity_input"] = basename(reader.path)
    raw["gravity_face_source"] = "rescaled_archived_horizontal_transfers"
    raw["experimental"] = true
    raw["mass_fix_enabled"] = true
    raw["global_mass_pin_enabled"] = true
    if haskey(raw, "mass_fix_target_ps_dry_pa")
        raw["gravity_source_target_ps_dry_pa"] = pop!(raw, "mass_fix_target_ps_dry_pa")
    end
    filter!(pair -> !BF.is_certificate_key(first(pair)), raw)
    PP.TransportBinary.payload_only_fidelity_header!(raw, PP.CubedSphereTargetGeometry, FT)
    raw["column_balance_weights"] = "hybrid_mass"
    raw["write_replay_check"] = true
    seek(io, h.header_bytes)
    worst_replay, worst_cfl, max_pin = 0.0, 0.0, 0.0
    for w in 1:h.nwindow
        steps = h.steps_per_window_by_window[w]
        m, dm, am, bm = map(s -> panels(reader, w, s), (:m, :dm, :am, :bm))
        m_next = map((a,b) -> a .+ b, m, dm)
        target, r0 = pin_endpoint!(m, cell, target)
        _, r1 = pin_endpoint!(m_next, cell, target)
        max_pin = max(max_pin, abs(r0-1), abs(r1-1))
        scale_faces!(am, bm, ft, face)
        balance = balance_cs_column_mass_fluxes!(am, bm, m, m_next, ft, degree, steps, scratch;
                                                  weights, fixed_global_mass=true)
        fill_cs_window_mass_tendency!(dm, m, m_next, steps)
        cm = ntuple(_ -> zeros(FT, mesh.Nc, mesh.Nc, h.nlevel+1), 6)
        diagnose_balanced_cs_cm!(cm, am, bm, dm, m, mesh.Nc, h.nlevel, balance, "gravity window $w", weights)
        gate = verify_cs_window_contract!(m, am, bm, cm, m_next, steps, w; replay_tol=replay_tolerance(FT))
        gate.positivity.ratio <= DEFAULT_POSITIVITY_CFL_LIMIT || error("window $w exceeds the source schedule's CFL limit")
        worst_replay = max(worst_replay, gate.replay.max_rel_err)
        worst_cfl = max(worst_cfl, gate.positivity.ratio)
        for p in eachindex(m)
            @. dm[p] = m_next[p] - m[p]
        end
        changed = (; m, am, bm, cm, dm)
        for s in h.payload_sections
            if haskey(changed, s)
                foreach(a -> write(io, a), changed[s])
            else
                write(io, section_view(reader, w, s))
            end
        end
    end
    position(io) == filesize(reader.path) || error("output payload size mismatch")
    raw["gravity_target_kg"] = target
    raw["gravity_max_endpoint_renormalization"] = max_pin
    raw["gravity_max_replay_relative_error"] = worst_replay
    raw["gravity_max_positivity_ratio"] = worst_cfl
    seekstart(io)
    write_padded_header!(io, raw, h.header_bytes)
    @info "Gravity archive" input=basename(reader.path) target worst_replay worst_cfl max_pin
    return target
end

function main(args)
    parser = ArgParseSettings(description="Apply WGS84 gravity to an ERA5 CS archive series (chronological order)")
    @add_arg_table! parser begin
        "--heights"
            help = "latitude (z=0), pressure-altitude (7 km reference scale height), or file of geometric heights in m, top first"
            required = true
        "--target-kg"
            help = "fixed dry inventory for continuing an earlier batch (default: first adjusted endpoint)"
            arg_type = Float64
        "output_dir"
            required = true
        "inputs"
            nargs = '+'
            required = true
    end
    opt = parse_args(args, parser)
    outdir = opt["output_dir"]
    mkpath(outdir)
    target = opt["target-kg"]
    isnothing(target) || isfinite(target) && target > 0 || error("invalid target kg")
    for path in opt["inputs"]
        output = joinpath(outdir, basename(path))
        ispath(output) && error("output already exists: $output")
        reader = TransportBinaryReader(path)
        try
            mktemp(outdir) do tmp, io
                target = transform!(io, reader, opt["heights"], target)
                close(io)
                close(TransportBinaryReader(tmp))
                # Publish only a complete archive, without overwriting a concurrent job.
                hardlink(tmp, output)
            end
        finally
            close(reader)
        end
    end
end

abspath(PROGRAM_FILE) == (@__FILE__) && main(ARGS)
