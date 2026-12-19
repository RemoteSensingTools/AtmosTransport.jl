# ===========================================================================
# Known run-configuration keys
#
# Every key the runtime reads, per table, so that `validate_config` can report
# keys a run would ignore: unknown (usually misspelled) keys are errors, known
# keys that the chosen kind or another setting leaves unread are warnings. Each
# list names the parser it mirrors; a parser that starts reading a new key adds
# it here.
# `[output.observations]`, `[output.time_mean]` and `[output.local_time]` are not
# listed: their parsers reject unknown keys themselves. The `fields` tables of
# the latter two are checked here like `[output.fields]`.
# ===========================================================================

# `tagged_fluxes` is expanded into `tracers` before the key checks
# (`_expand_tagged_fluxes`, which checks the keys of its groups).
const _TOP_LEVEL_TABLES = ("input", "architecture", "numerics", "run", "advection",
                           "diffusion", "convection", "chemistry", "tracers", "output",
                           "init", "logging", "checks", "tagged_fluxes")

# `expand_binary_paths`, `_validate_input_binary_expectations`, `InputStager`.
const _INPUT_KEYS = ("binary_paths", "folder", "start_date", "end_date", "file_pattern",
                     "expected_nlevel", "required_preprocessor_contract",
                     "require_adaptive_substeps", "validate_replay", "staging")
const _INPUT_STAGING_KEYS = ("enabled", "dir", "lookahead_days", "keep_behind_days",
                             "cleanup_on_exit")
const _ARCHITECTURE_KEYS = ("use_gpu", "backend", "cs_kernels")  # architecture and kernel policy
const _NUMERICS_KEYS = ("float_type",)                   # `_cfg_float_type`

# `[run]`. `reset_air_mass_each_window` and the advection keys, which moved to
# `[advection]`, are read only to reject them (`_advection_section`).
const _RUN_KEYS = ("start_window", "stop_window", "air_mass_reset_mode", "physics_cadence",
                   "air_mass_update",
                   "prefetch_windows", "Hp", "halo_padding", "tracer_name",
                   "reset_air_mass_each_window")
const _ADVECTION_KEYS = _ADVECTION_SPEC_KEYS                              # `advection_spec`
const _ADVECTION_ONLY_KEYS = ("check_binary_cfl",)  # `binary_cfl_check`; no legacy `[run]` form
const _DIFFUSION_KEYS = ("kind", "value", "surface_flux_boundary", "type")  # `diffusion_spec`
const _COLLAB_LU_KEYS = ("tile_workspace_gib", "use_collab_lu", "lmax_conv", "n_merge")
const _IFS_CONVECTION_KEYS = ("cfl_limit", "variant")
const _CONVECTION_KEYS = ("kind", "clamp", "cloud_base", _COLLAB_LU_KEYS...,
                          _IFS_CONVECTION_KEYS...)                       # `convection_spec`
const _CHEMISTRY_KEYS = ("kind", "half_lives_seconds")                   # `chemistry_spec`
const _LOGGING_KEYS = ("level", "progress", "progress_interval_windows")  # `run_logging`
const _CHECKS_KEYS = ("nan_check", "nan_check_interval_windows")          # `run_checks`

# Initial conditions (`InitialConditionIO`), by the kinds that read them
# (`kind` applies to every kind; `background` is the south value of a
# latitude step and the base of a blob).
const _INIT_KIND_KEYS = (
    latitude_step  = ("background", "south_value", "south", "north_value", "north",
                      "split_lat_deg"),
    gaussian_blob  = ("background", "lon0_deg", "lat0_deg", "sigma_lon_deg", "sigma_lat_deg",
                      "amplitude"),
    bl_enhanced    = ("background", "n_layers", "enhancement"),
    file           = ("file", "variable", "humidity_variable", "time_index", "vertical_order"),
    cs_native      = ("file", "variable", "humidity_variable", "time_index",
                      "vertical_order", "clamp_negative"),
    pressure_layer = ("lowest_layer", "psurf_fraction", "total_molecules"),
    pressure_gaussian = ("psurf_fraction", "width", "total_molecules"),
    uniform        = ("background",),
)
const _INIT_KEYS = Tuple(unique(vcat(["kind", "background"],
                                     collect(Iterators.flatten(values(_INIT_KIND_KEYS))))))

# Every `init.kind` the builders accept (on some topology), with its key group.
_init_spec_group(::Type{UniformInitialConditionSpec}) = :uniform
_init_spec_group(::Type{LatitudeStepInitialConditionSpec}) = :latitude_step
_init_spec_group(::Type{BoundaryLayerEnhancedInitialConditionSpec}) = :bl_enhanced
_init_spec_group(::Type{GaussianBlobInitialConditionSpec}) = :gaussian_blob
_init_spec_group(::Type{FileInitialConditionSpec}) = :file
_init_spec_group(::Type{CatrineCO2InitialConditionSpec}) = :file
_init_spec_group(::Type{CSNativeInitialConditionSpec}) = :cs_native
_init_spec_group(::Type{PressureLayerInitialConditionSpec}) = :pressure_layer
_init_spec_group(::Type{PressureGaussianInitialConditionSpec}) = :pressure_gaussian
const _INIT_KINDS = Dict(alias => _init_spec_group(spec)
                         for (alias, spec) in INITIAL_CONDITION_KINDS)

# An unknown kind (`nothing`) is reported by the initial-condition builder.
_init_kind_group(kind::AbstractString) = get(_INIT_KINDS, lowercase(kind), nothing)

# Surface fluxes (`build_surface_flux_source`). `month` is read by two kinds,
# the series keys only by time-varying sources.
const _SURFACE_FLUX_KEYS = ("kind", "file", "variable", "time_index", "month", "year",
                            "files", "file_pattern", "scale", "species",
                            "time_varying", "temporal_scheme", "hold_outside_coverage",
                            "regridding")
const _SURFACE_FLUX_MONTH_KINDS = ("gridfed_fossil_co2", "zhang_rn222")
const _SURFACE_FLUX_SERIES_KEYS = ("files", "file_pattern", "temporal_scheme",
                                   "hold_outside_coverage")

_lower(value) = value isa AbstractString ? lowercase(value) : nothing
_kind_string(section, default) = _lower(get(section, "kind", default))

# What the key checks found: unknown keys and names are errors (the run stops
# before opening a binary); known keys that a setting leaves unread are warnings.
struct ConfigKeyFindings
    errors   :: Vector{String}
    warnings :: Vector{String}
end
ConfigKeyFindings() = ConfigKeyFindings(String[], String[])

# An error for the keys of `table` that are not in `allowed`.
function _report_unknown!(f::ConfigKeyFindings, table, allowed, label)
    table isa AbstractDict || return f
    unknown = unknown_key_messages(table, allowed)
    isempty(unknown) || push!(f.errors, "$(label): unknown option(s) $(join(unknown, ", ")).")
    return f
end

# A warning for each key of `table` in `keys` that the run leaves unread.
function _report_unread!(f::ConfigKeyFindings, table, keys, label, reason)
    table isa AbstractDict || return f
    present = [k for k in keys if haskey(table, k)]
    isempty(present) ||
        push!(f.warnings, "$(label): $(join(present, ", ")) $(length(present) == 1 ? "is" : "are") " *
                          "ignored $(reason).")
    return f
end

# All but the first present key of an alias group are ignored.
function _report_shadowed!(f::ConfigKeyFindings, table, group, label)
    present = [k for k in group if haskey(table, k)]
    length(present) > 1 &&
        push!(f.warnings, "$(label): $(join(present[2:end], ", ")) $(length(present) == 2 ? "is" : "are") " *
                          "ignored because `$(present[1])` is set.")
    return f
end

"""
    _config_key_findings(cfg) -> ConfigKeyFindings

Keys of a run config that the run would ignore. Unknown keys (with a
suggestion when one is close) and per-tracer output settings for tracers the
run does not carry are errors; known keys that the chosen kind or another
setting leaves unread are warnings. Tables of the wrong type are left to
`_check_config_table_shapes!`.
"""
function _config_key_findings(cfg::AbstractDict)
    w = ConfigKeyFindings()
    unknown_tables = unknown_key_messages(cfg, _TOP_LEVEL_TABLES)
    isempty(unknown_tables) ||
        push!(w.errors, "unknown top-level table(s) or key(s) $(join(unknown_tables, ", ")).")

    input = get(cfg, "input", nothing)
    _report_unknown!(w, input, _INPUT_KEYS, "[input]")
    if input isa AbstractDict
        haskey(input, "binary_paths") &&
            _report_unread!(w, input, ("end_date", "file_pattern"), "[input]", "with `binary_paths`")
        staging = get(input, "staging", nothing)
        _report_unknown!(w, staging, _INPUT_STAGING_KEYS, "[input.staging]")
        staging isa AbstractDict && get(staging, "enabled", false) === false &&
            _report_unread!(w, staging, ("dir", "lookahead_days", "keep_behind_days", "cleanup_on_exit"),
                          "[input.staging]", "while staging is disabled")
    end
    _report_unknown!(w, get(cfg, "architecture", nothing), _ARCHITECTURE_KEYS, "[architecture]")
    _report_unknown!(w, get(cfg, "numerics", nothing), _NUMERICS_KEYS, "[numerics]")

    run = get(cfg, "run", nothing)
    tracers = get(cfg, "tracers", nothing)
    if run isa AbstractDict
        # The advection keys moved to [advection]; `_advection_section` names the
        # new place, so they are not reported as unknown here as well.
        _report_unknown!(w, run, (_RUN_KEYS..., _ADVECTION_KEYS...), "[run]")
        tracers isa AbstractDict &&
            _report_unread!(w, run, ("tracer_name",), "[run]", "because [tracers] defines the tracers")
    end
    _advection_key_findings!(w, get(cfg, "advection", nothing), "[advection]")
    _diffusion_key_findings!(w, get(cfg, "diffusion", nothing))
    _convection_key_findings!(w, get(cfg, "convection", nothing))
    _chemistry_key_findings!(w, get(cfg, "chemistry", nothing))
    _logging_key_findings!(w, get(cfg, "logging", nothing))
    _checks_key_findings!(w, get(cfg, "checks", nothing))

    if haskey(cfg, "init")
        tracers isa AbstractDict ?
            push!(w.warnings, "top-level [init] is ignored because [tracers] defines the tracers.") :
            _init_key_findings!(w, cfg["init"], "[init]")
    end
    if tracers isa AbstractDict
        for (name, tracer) in pairs(tracers)
            tracer isa AbstractDict && _tracer_key_findings!(w, tracer, "tracers.$(name)")
        end
    end
    run_tracer = run isa AbstractDict ? get(run, "tracer_name", "CO2") : "CO2"
    carried = tracers isa AbstractDict ? Set(String.(keys(tracers))) :
              run_tracer isa AbstractString ? Set([run_tracer]) : nothing
    _output_key_findings!(w, get(cfg, "output", nothing), carried)
    # The tracers of one `[tagged_fluxes]` group share their tables, so their
    # findings repeat under the group's label; report each once.
    unique!(w.errors)
    unique!(w.warnings)
    return w
end

function _advection_key_findings!(w, section, label)
    section isa AbstractDict || return w
    _report_unknown!(w, section, (_ADVECTION_KEYS..., _ADVECTION_ONLY_KEYS...), label)
    scheme = _lower(get(section, "scheme", "upwind"))
    scheme in ("upwind", "slopes", "none") &&
        _report_unread!(w, section, ("ppm_order",), label, "with scheme = \"$(scheme)\"")
    scheme in ("linrood", "none") &&
        _report_unread!(w, section, ("check_binary_cfl",), label, "with scheme = \"$(scheme)\"")
    return w
end

function _diffusion_key_findings!(w, section)
    section isa AbstractDict || return w
    _report_unknown!(w, section, _DIFFUSION_KEYS, "[diffusion]")
    haskey(section, "kind") &&
        _report_unread!(w, section, ("type",), "[diffusion]", "next to `kind` (legacy key)")
    kind = _kind_string(section, "none")
    kind === nothing && return w
    kind == "constant" ||
        _report_unread!(w, section, ("value",), "[diffusion]", "unless kind = \"constant\"")
    kind == "none" &&
        _report_unread!(w, section, ("surface_flux_boundary",), "[diffusion]", "with kind = \"none\"")
    return w
end

function _convection_key_findings!(w, section)
    section isa AbstractDict || return w
    _report_unknown!(w, section, _CONVECTION_KEYS, "[convection]")
    kind = _kind_string(section, "none")
    kind === nothing && return w
    kind == "cmfmc" || _report_unread!(w, section, ("clamp",), "[convection]",
                                     "unless kind = \"cmfmc\"")
    kind in ("tm5", "cmfmc_matrix") ||
        _report_unread!(w, section, _COLLAB_LU_KEYS, "[convection]",
                      "unless kind = \"tm5\" or \"cmfmc_matrix\"")
    kind == "ifs" || _report_unread!(w, section, _IFS_CONVECTION_KEYS, "[convection]",
                                     "unless kind = \"ifs\"")
    return w
end

function _chemistry_key_findings!(w, section)
    section isa AbstractDict || return w
    _report_unknown!(w, section, _CHEMISTRY_KEYS, "[chemistry]")
    _kind_string(section, "none") == "none" &&
        _report_unread!(w, section, ("half_lives_seconds",), "[chemistry]", "with kind = \"none\"")
    return w
end

function _logging_key_findings!(w, section)
    section isa AbstractDict || return w
    _report_unknown!(w, section, _LOGGING_KEYS, "[logging]")
    _lower(get(section, "progress", "bar")) == "lines" ||
        _report_unread!(w, section, ("progress_interval_windows",), "[logging]",
                        "unless progress = \"lines\"")
    return w
end

function _checks_key_findings!(w, section)
    section isa AbstractDict || return w
    _report_unknown!(w, section, _CHECKS_KEYS, "[checks]")
    get(section, "nan_check", true) === false &&
        _report_unread!(w, section, ("nan_check_interval_windows",), "[checks]",
                        "with nan_check = false")
    return w
end

function _init_key_findings!(w, init, label)
    init isa AbstractDict || return w
    _report_unknown!(w, init, _INIT_KEYS, label)
    kind = _kind_string(init, "uniform")
    group = kind === nothing ? nothing : _init_kind_group(kind)
    group === nothing && return w
    read = ("kind", _INIT_KIND_KEYS[group]...)
    unread = [k for k in _INIT_KEYS if !(k in read)]
    _report_unread!(w, init, unread, label, "with kind = \"$(kind)\"")
    _report_shadowed!(w, init, ("south_value", "south"), label)
    return _report_shadowed!(w, init, ("north_value", "north"), label)
end

function _surface_flux_key_findings!(w, sf, label)
    sf isa AbstractDict || return w
    _report_unknown!(w, sf, _SURFACE_FLUX_KEYS, label)
    kind = _kind_string(sf, "none")
    # No source: nothing but `kind` is read (an omitted kind means "none").
    kind == "none" && return _report_unread!(w, sf, filter(!=("kind"), _SURFACE_FLUX_KEYS), label,
                                           "with kind = \"none\" (the default); no flux is emitted")
    kind === nothing || kind == "lmdz_co2" || kind in _SURFACE_FLUX_MONTH_KINDS ||
        _report_unread!(w, sf, ("month",), label, "unless kind = \"gridfed_fossil_co2\" or \"zhang_rn222\"")
    if get(sf, "time_varying", false) === true
        # A regular-grid series reads `files`, else the twelve months of
        # `file_pattern`, else `file`; a native cubed-sphere series reads
        # `file`. Both read every slice: never `time_index` or `month`.
        if kind in ("lmdz_co2", "gridfed_fossil_co2")
            _report_shadowed!(w, sf, ("files", "file_pattern", "file"), label)
        elseif kind == "cs_native"
            _report_unread!(w, sf, ("files", "file_pattern"), label, "by a cs_native series")
        end
        _report_unread!(w, sf, ("time_index", "month"), label, "with time_varying = true")
    else
        _report_unread!(w, sf, _SURFACE_FLUX_SERIES_KEYS, label, "unless time_varying = true")
        kind == "lmdz_co2" &&
            _report_unread!(w, sf, ("time_index",), label,
                            "when in range by a static lmdz_co2 source (time mean); it must still be a valid index")
    end
    return w
end

# `table` is the tracer's TOML path, e.g. "tracers.co2".
function _tracer_key_findings!(w, tracer, table)
    flat_init = _TRACER_FLAT_INIT_KEYS
    flat_flux = first.(_TRACER_FLAT_SURFACE_FLUX_KEYS)
    label = "[$(table)]"
    _report_unknown!(w, tracer, ("init", "surface_flux", flat_init..., flat_flux...), label)
    haskey(tracer, "init") &&
        _report_unread!(w, tracer, flat_init, label, "because [$(table).init] exists")
    haskey(tracer, "surface_flux") &&
        _report_unread!(w, tracer, flat_flux, label, "because [$(table).surface_flux] exists")
    region = haskey(tracer, "surface_flux") ? tagged_flux_region(tracer["surface_flux"]) : nothing
    if region !== nothing
        # A `[tagged_fluxes]` tracer: its tables are the group's.
        group = "[tagged_fluxes.$(region.group)"
        _init_key_findings!(w, tracer["init"], "$(group).init]")
        sf = filter(kv -> first(kv) != TAGGED_REGION_KEY, tracer["surface_flux"])
        return _surface_flux_key_findings!(w, sf, "$(group).flux]")
    end
    if haskey(tracer, "init")
        _init_key_findings!(w, tracer["init"], "[$(table).init]")
    else    # flat init keys keep their names
        _init_key_findings!(w, _tracer_init_cfg(tracer), label)
    end
    if haskey(tracer, "surface_flux")
        _surface_flux_key_findings!(w, tracer["surface_flux"], "[$(table).surface_flux]")
    elseif any(k -> haskey(tracer, k), flat_flux)
        # Flat keys, checked under their `surface_flux` names.
        _surface_flux_key_findings!(w, _tracer_surface_flux_cfg(tracer),
                                    "$(label) (flat surface_flux_* keys)")
    end
    return w
end

# `carried`: the run's tracer names, or `nothing` when they cannot be known.
function _output_key_findings!(w, output, carried)
    output isa AbstractDict || return w
    _report_unknown!(w, output, OUTPUT_KEYS, "[output]")
    _report_shadowed!(w, output, OUTPUT_PATH_KEYS, "[output]")
    _report_shadowed!(w, output, SNAPSHOT_SCHEDULE_KEYS, "[output]")
    any(k -> haskey(output, k), SNAPSHOT_INTERVAL_KEYS) ||
        _report_unread!(w, output, ("start_hour", "stop_hour"), "[output]",
                      "without an interval key ($(join(SNAPSHOT_INTERVAL_KEYS, ", ")))")
    format = get(output, "format", "netcdf")
    # The time-aggregated NetCDF products read deflate_level and shuffle whatever the format.
    aggregated = any(("time_mean", "local_time")) do k
        product = get(output, k, nothing)
        product isa AbstractDict && get(product, "enabled", true) !== false
    end
    format isa AbstractString && get(OUTPUT_FORMATS, Symbol(lowercase(format)), nothing) isa BinaryMmapOutput &&
        _report_unread!(w, output, aggregated ? ("fields",) : ("fields", "deflate_level", "shuffle"),
                        "[output]", "with format = \"binary_mmap\" (snapshots carry every field, uncompressed)")
    _output_fields_key_findings!(w, get(output, "fields", nothing), "output.fields", carried)
    for table in ("time_mean", "local_time")
        product = get(output, table, nothing)
        product isa AbstractDict &&
            _output_fields_key_findings!(w, get(product, "fields", nothing), "output.$(table).fields",
                                         carried)
    end
    return w
end

# One `fields` table; `table` is its TOML path, e.g. "output.fields".
function _output_fields_key_findings!(w, fields, table, carried)
    fields isa AbstractDict || return w
    _report_unknown!(w, fields, OUTPUT_FIELDS_KEYS, "[$(table)]")
    _report_shadowed!(w, fields, OUTPUT_PER_TRACER_KEYS, "[$(table)]")
    _report_shadowed!(w, fields, OUTPUT_COLUMN_MASS_KEYS, "[$(table)]")
    selected = get(fields, "tracers", nothing)
    if carried !== nothing && selected isa AbstractVector
        for name in selected
            name isa AbstractString && !(name in carried) &&
                push!(w.errors, "[$(table)].tracers: `$(name)` is not a tracer of the run.")
        end
    end
    per_tracer_key = findfirst(k -> haskey(fields, k), OUTPUT_PER_TRACER_KEYS)
    per_tracer = per_tracer_key === nothing ? nothing : fields[OUTPUT_PER_TRACER_KEYS[per_tracer_key]]
    per_tracer isa AbstractDict || return w
    for (name, entry) in pairs(per_tracer)
        label = "[$(table).per_tracer.$(name)]"
        carried === nothing || String(name) in carried ||
            push!(w.errors, "$(label): `$(name)` is not a tracer of the run.")
        entry isa AbstractDict || continue
        _report_unknown!(w, entry, TRACER_OUTPUT_FIELDS_KEYS, label)
        _report_shadowed!(w, entry, OUTPUT_COLUMN_MASS_KEYS, label)
    end
    return w
end
