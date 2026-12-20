"""Cubed-sphere spectral staging, conservative regridding, coarsening and contracts."""
module CubedSphereTarget

import ..Spectral: mass_target_offset

import ...State
import ...AtomicFiles: open_atomic_staging, abandon_atomic_staging
import ...Grids: canonical_seams, cs_panel_edge_seam, cs_seam_axis, cs_seam_face_index,
    reciprocal_edge, seam_mirror_sign, EDGE_EAST, EDGE_WEST, EDGE_NORTH, EDGE_SOUTH
import ...MetDrivers.BinaryFormat: section_shape, write_padded_header!, is_certificate_key,
    unavailable_fidelity_header, set_transport_header_steps_per_window_schedule!
import ...Grids: panel_cell_center_lonlat, CS_PANEL_COUNT,
    CubedSphereMesh,
    HybridSigmaPressure,
    LatLonMesh,
    cell_areas,
    center_law,
    coordinate_law,
    cs_definition,
    cs_geometry_tags,
    longitude_offset_deg,
    panel_convention,
    unpack_flat_to_panels_2d!,
    unpack_flat_to_panels_3d!
import ...MetDrivers: ReplayScratch,
    flux_application_seconds,
    flux_kind,
    replay_tolerance,
    surface_pressure_basis,
    verify_window_continuity_cs
import ...MetDrivers.BinaryFormat: NoFluxConstructionHeader, PointSampledSpectralFluxesHeader,
    RegriddedTransportBinaryHeader, TM5_PBL_FIELD_NAMES, TM5_PBL_PAYLOAD_SECTIONS,
    CubedSphereBinaryGeometry,
    LatLonBinaryGeometry,
    binary_dry_mass_target,
    binary_geometry,
    close_streaming_transport_binary!,
    dry_mass_pin_enabled,
    grid_type,
    open_streaming_cs_transport_binary,
    set_streaming_steps_per_window_schedule!,
    write_streaming_cs_window!
import ...MetDrivers.BinaryReaders: section_view, TransportBinaryReader,
    delta_semantics,
    has_tm5_convection,
    load_flux_delta_window!,
    load_surface_window!,
    load_tm5_convection_window!,
    load_window!,
    mesh_definition,
    tm5_convection_mass_basis
import ...Parameters: ADAPTIVE_SUBSTEP_MAX_REFINEMENTS,
    COARSEN_SUBSTEP_CFL_TARGET,
    DEFAULT_MAX_STEPS_PER_WINDOW,
    DEFAULT_POISSON_BALANCE_MAX_ITER,
    DEFAULT_POISSON_BALANCE_TOL,
    DEFAULT_POISSON_PROJECT_EVERY,
    DEFAULT_POSITIVITY_CFL_LIMIT,
    GEOS_MASS_FLUX_CONVENTION_KEY,
    GEOS_MASS_FLUX_FACE_HUMIDITY_KEY,
    HORIZONTAL_BALANCE_TAG,
    IFS_EARTH_RADIUS,
    STANDARD_GRAVITY,
    TM5_CONVECTION_SOURCE_KEY,
    TM5_EC2TM_CONVENTION_KEY
import ..Common: validate_tm5_pbl_target, AbstractColumnWeights,
    AbstractTargetGeometry,
    CubedSphereTargetGeometry,
    ERA5SpectralSettings,
    LatLonTargetGeometry,
    MAX_SPECIFIC_HUMIDITY,
    build_target_geometry,
    column_weights,
    nlat,
    nlon,
    open_preprocessing_staging,
    spectral_column_weights,
    validate_column_balance_weights,
    with_column_weights_record,
    with_replay_record
import ..MassClosure: LineIntegralFaceFluxes,
    PanelAverageFluxes,
    VectorFaceFluxes,
    balance_cs_column_mass_fluxes!,
    build_wind_regrid,
    diagnose_balanced_cs_cm!,
    face_flux_method,
    face_fluxes!,
    fill_cs_layer_thickness!,
    flux_header_face_interpolation,
    flux_header_wind_regrid,
    line_integral_face_fluxes!,
    prepare_cell_winds!,
    reconstruct_cs_fluxes!,
    recover_ll_cell_center_winds!,
    regrid_winds!,
    rotate_winds_to_panel_local!,
    sync_all_cs_boundary_mirrors!,
    validate_flux_construction
import ..LatLonTarget: tm5_target_coordinates, TM5PBLInputCache, load_tm5_pbl_target_window

import ..Spectral: apply_dry_basis_native!,
    era5_spectral_paths,
    next_day_hour0,
    read_day_spectral,
    spectral_to_native_fields!,
    vertical_mapping_method
import ...Quantities: ExtensiveCellField,
    IntensiveCellField,
    QuantityKind
import ...Regridding: apply_regridder!,
    build_regridder,
    coarsen_area_weighted!,
    coarsen_sum!,
    coarsen_xface_sum!,
    coarsen_yface_sum!
import ...State: DrySurfacePressure,
    TotalSurfacePressure
import Dates: Date,
    Dates
import GRIB: GRIB
import ..LatLonTarget: allocate_merge_workspace,
    allocate_qv_workspace,
    allocate_transform_workspace,
    apply_dry_basis_if_needed!,
    apply_mass_fix_if_needed!,
    log_mass_fix_configuration,
    merge_native_window!,
    next_day_merged_fields,
    read_window_qv!,
    should_log_window
import ..TransportBinary: AbstractColumnClosureRecord,
    AbstractWindowContract,
    AbstractWindowWorkspace,
    CubedSphereBinaryWriter,
    FidelitySampleMap,
    FluxFidelityEvidenceBundle,
    LineIntegralFidelityStencil,
    NoColumnClosureRecord,
    NoFluxFidelityEvidence,
    NoSourceOmegaEvidence,
    POLE_ROW_ZONAL_FLUX_KEY,
    PreverifiedWindow,
    ReadyWindow,
    SourceHasNoOmega,
    SourcePayloadOnly,
    SubstepSchedulePolicy,
    UnifiedPreprocessorDay,
    allocate_window_workspace,
    capture_cs_wind_flux_samples,
    close_streaming_binary!,
    column_closure_record,
    combine_captured_flux_samples,
    driver_after_write_window!,
    driver_before_close_writer!,
    driver_drain_ready_windows!,
    driver_flush_final_windows!,
    driver_ingest_window!,
    driver_windows_per_day,
    exact_steps_per_window,
    flux_fidelity_method,
    ingest_window!,
    init_positivity_accumulator,
    initial_substeps,
    next_substeps,
    output_binary_path,
    payload_only_fidelity_header!,
    process_day,
    promote_streaming_binary!,
    rescale_substep_amounts!,
    rescaled_column_closure_record,
    run_unified_preprocessor_day!,
    set_contract_steps_schedule!,
    summarize_positivity_status,
    summarize_status!,
    update_accumulator!,
    update_positivity_accumulator,
    validate_cfl_limit,
    validate_replay_tol,
    verify_substep_positivity_cs!,
    verify_window!,
    wind_derived_evidence,
    write_window!,
    writer_staging_path
using Printf: @sprintf

import ..TransportBinary: cached_or_build!

export CSSpectralUnifiedDriverContext,
    CSWorst,
    CubedSphereContract,
    CubedSpherePreprocessWorkspace,
    CubedSphereSpectralWindowWorkspace,
    allocate_cs_preprocess_workspace,
    carried_tm5_convection_record,
    coarsen_nested_cs_transport_binary,
    convert_cs_mass_target_to_delta!,
    copy_cs_panels!,
    cs_spectral_contract_diag!,
    fill_cs_window_mass_tendency!,
    init_cs_positivity_accumulator,
    rebuild_spectral_window_fluxes!,
    regrid_2d_to_cs_panels!,
    regrid_3d_to_cs_panels!,
    regrid_ll_binary_to_cs,
    regrid_transport_binary,
    summarize_cs_positivity_status,
    update_cs_positivity_accumulator,
    verify_cs_window_contract!,
    verify_write_replay_cs!

include("cs_transport_helpers.jl")
include("cubed_sphere_contracts.jl")
include("sweep_courant.jl")
export CombinedCourant, SweepCourant, reschedule_cs_binary
import ..Common: TM5SpectralFluxes, PointSampledSpectralFluxes, balance_window_layers!,
    spectral_construction, validate_spectral_construction, validate_spectral_vertical,
    GPUSynthesis, AutoSynthesisPrecision
import ..Spectral: CSSpectralQuadrature, CSSpectralIntegralWorkspace, TM5EndpointPlan,
    construct_tm5_endpoint, with_spectral_hours, spectral_synthesis_metadata,
    era5_thermo_path, read_thermo_coordinates, read_qv_from_thermo
import ..MassClosure: cs_cell_face_degree, cs_spectral_face_geometry
import ..LatLonTarget: LatLonBilinearWeights, interpolate_ll_qv!
import ...MetDrivers.BinaryFormat: TM5SpectralFluxesHeader, abandon_streaming_transport_binary!
import ..TransportBinary: tm5_flux_evidence
import ..MassClosure: DirectCSPoisson, CSPoissonScratch, balance_cs_level!,
    cs_face_divergence!, sync_cs_mirrors!, _ArrayTarget
import ..LatLonTarget: tm5_horizontal_convergence, balance_tm5_layers!, dry_target_fluxes!

include("cubed_sphere_spectral.jl")
include("tm5_spectral_day.jl")
include("cubed_sphere_regrid.jl")
include("cubed_sphere_coarsen.jl")

export fill_dry_mass_flux_thickness!, cs_total_air_mass, derive_c180_dry_mass!, fill_cs_mass_delta_payload!, pin_cs_global_air_mass!, pin_cs_global_air_mass_from_sensitivity!, ps_from_air_mass!
include("mass_helpers.jl")

end # module CubedSphereTarget
