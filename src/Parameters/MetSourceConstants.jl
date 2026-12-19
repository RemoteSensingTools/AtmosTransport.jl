# =============================================================================
# Met-source constants
# =============================================================================
#
# Fixed properties of the external meteorological datasets that the readers and
# preprocessors rely on: level counts, archive cadences, accumulation periods
# and grid offsets. Values a run config can override still default to these.
# =============================================================================

"Model levels of the ECMWF IFS L137 grid on which ERA5 is archived."
const ERA5_NATIVE_LEVEL_COUNT = 137

# Interface selections for the ERA5 L137 hybrid coordinate. Values use the
# ECMWF/TM5 half-level numbering: 0 is the model top and 137 is the surface.
# Tuples keep the process-wide recipes immutable; preprocessing returns a
# Vector copy to callers that need one.

"TM5-MP r1112 `levels/ml137/tropo34` interface list, exactly as written."
const ECHLEVS_ML137_TROPO34 = (
    137, 134, 129, 124, 119, 114, 110, 105, 101,  97,
     93,  88,  84,  81,  78,  76,  73,  70,  67,  65,
     62,  59,  57,  54,  51,  46,  42,  37,  32,  27,
     22,  17,  12,   7,   0,
)

"TM5 cy3-4dvar `levels/ml137/tropo34a` (CAMS73) interface list, exactly as written."
const ECHLEVS_ML137_TROPO34A = (
    137, 134, 131, 126, 122, 117, 113, 109, 105, 102,
     98,  96,  94,  92,  90,  88,  85,  83,  81,  78,
     75,  73,  70,  67,  64,  61,  57,  54,  51,  44,
     34,  26,  20,  14,   0,
)

# AtmosTransport-native recipes. These values are the `137 - e` transforms
# of the recipes predating TM5-numbered selection, so correcting the selector
# leaves their physical grids bit-identical.
const ECHLEVS_ML137_66L = (
      0,   2,   7,  12,  17,  22,  27,  32,  37,  41,
     44,  47,  50,  53,  56,  59,  62,  65,  68,  71,
     74,  77,  79,  81,  83,  85,  87,  89,  91,  93,
     95,  97,  99, 101, 103, 105, 107, 108, 109, 110,
    111, 112, 113, 114, 115, 116, 117, 118, 119, 120,
    121, 122, 123, 124, 125, 126, 127, 128, 129, 130,
    131, 132, 133, 134, 135, 136, 137,
)

const ECHLEVS_ML137_CFL94 = (
      0,  12,  24,  28,  32,  36,  40,  44,  48,  52,
     53,  54,  55,  56,  57,  58,  59,  60,  61,  62,
     63,  64,  65,  66,  67,  68,  69,  70,  71,  72,
     73,  74,  75,  76,  77,  78,  79,  80,  81,  82,
     83,  84,  85,  86,  87,  88,  89,  90,  91,  92,
     93,  94,  95,  96,  97,  98,  99, 100, 101, 102,
    103, 104, 105, 106, 107, 108, 109, 110, 111, 112,
    113, 114, 115, 116, 117, 118, 119, 120, 121, 122,
    123, 124, 125, 126, 127, 128, 129, 130, 131, 132,
    133, 134, 135, 136, 137,
)

const ECHLEVS_ML137_CFL85 = (
      0,  12,  24,  28,  32,  36,  40,  44,  48,  52,
     53,  55,  57,  59,  61,  63,  65,  67,  69,  71,
     72,  73,  74,  75,  76,  77,  78,  79,  80,  81,
     82,  83,  84,  85,  86,  87,  88,  89,  90,  91,
     92,  93,  94,  95,  96,  97,  98,  99, 100, 101,
    102, 103, 104, 105, 106, 107, 108, 109, 110, 111,
    112, 113, 114, 115, 116, 117, 118, 119, 120, 121,
    122, 123, 124, 125, 126, 127, 128, 129, 130, 131,
    132, 133, 134, 135, 136, 137,
)

const ECHLEVS_ML137_FULL = Tuple(0:ERA5_NATIVE_LEVEL_COUNT)

"Named ERA5 L137 interface selections accepted by preprocessing configs."
const ERA5_L137_ECHLEVS_PRESETS = (
    ml137_tropo34  = ECHLEVS_ML137_TROPO34,
    ml137_tropo34a = ECHLEVS_ML137_TROPO34A,
    ml137_66L      = ECHLEVS_ML137_66L,
    ml137_cfl94    = ECHLEVS_ML137_CFL94,
    ml137_cfl85    = ECHLEVS_ML137_CFL85,
    ml137_full     = ECHLEVS_ML137_FULL,
)

"Interval of the ERA5 hourly analyses, and accumulation period of its hourly accumulated fields [s]."
const ERA5_MET_INTERVAL_SECONDS = 3600.0

"""
Transport-binary header key recording the air-mass basis (`"dry"` or
`"moist"`) of the TM5 convection sections.
"""
const TM5_CONVECTION_MASS_BASIS_KEY = "tm5_convection_mass_basis"

"""
Transport-header key naming the source of the TM5 convection sections. ERA5
N320 binaries record `"ec2tm_from_rates(udmf,ddmf,udrf,ddrf)"` (or `"none"`
without convection); the lat-lon → cubed-sphere regrid copies its source's
value (`"unrecorded"` when the source has none).
"""
const TM5_CONVECTION_SOURCE_KEY = "tm5_convection_source"

"""
Transport-header key recording the index convention of TM5 convection sections
derived from ERA5 by `ec2tm_from_rates!`; its current value is
[`TM5_EC2TM_CONVENTION`](@ref).
"""
const TM5_EC2TM_CONVENTION_KEY = "tm5_ec2tm_convention"

"""
Current ERA5 → TM5 convection convention. As in TM5 (`tmm.F90`,
`ECconv_to_TMconv`): ERA5 UDMF/DDMF level `k` is the flux through the top of
layer `k`, none crosses the ground, and the cloud (downdraft) top is the layer
above the first interface that carries flux. Unlike TM5: the downdraft
detrainment archived on level `k` is that of layer `k - 1`, as the IFS stores
it (`ec2tm_from_rates!`, `ddrf_layer_above`). ERA5-derived TM5 sections without
this value were built with the convention of issue #54 or with TM5's
same-layer downdraft detrainment (`"tm5_halflevel_v2"`) and are rejected when
a binary is opened.
"""
const TM5_EC2TM_CONVENTION = "tm5_halflevel_v3"

"""
GEOS FV3 dynamics time step [s]. GEOS-FP and GEOS-IT accumulate the mass fluxes
`MFXC`/`MFYC` over this step, not over the hourly met interval.
"""
const GEOS_MASS_FLUX_DT_SECONDS = 450.0

"""
Transport-header key with which the GEOS native cubed-sphere preprocessor
records how it read the FV3 mass fluxes `MFXC`/`MFYC`; its current value is
[`GEOS_MASS_FLUX_CONVENTION`](@ref).
"""
const GEOS_MASS_FLUX_CONVENTION_KEY = "geos_mass_flux_convention"

"""
Current reading of GEOS `MFXC`/`MFYC`: `MFXC[i, j]` is the flux through the
west face of cell `(i, j)` and `MFYC[i, j]` through its south face (FV3
storage; a panel's east/north edge faces come from the neighbouring panel),
and both are total-air fluxes converted to dry air with a `(1 - q)` face
factor. GEOS binaries without this key put `MFXC`/`MFYC` on the east/north
faces, one cell off, and kept them as total air: their horizontal fluxes are
wrong and must be regenerated.
"""
const GEOS_MASS_FLUX_CONVENTION = "fv3_west_south_total_air_to_dry_v1"

"""
Transport-header key with which the GEOS native cubed-sphere preprocessor
records the face-humidity rule of the total-air → dry conversion of
`MFXC`/`MFYC` (`"centered"` or `"gchp_cell"`, the rule's `face_humidity_tag`).
"""
const GEOS_MASS_FLUX_FACE_HUMIDITY_KEY = "geos_mass_flux_face_humidity"

"""
Transport-header key that marks a binary written by the GEOS native
cubed-sphere preprocessor (it records the native → target resolution
strategy). Only that preprocessor writes it, and it has done so since before
[`GEOS_MASS_FLUX_CONVENTION_KEY`](@ref) existed, so the reader uses it to find
GEOS native binaries that lack the mass-flux convention record.
"""
const GEOS_NATIVE_BINARY_MARKER_KEY = "geos_cs_resolution_strategy"

"Interval of the GEOS-FP / GEOS-IT hourly CTM collections [s]."
const GEOS_MET_INTERVAL_SECONDS = 3600.0

"Interval of the GEOS and MERRA-2 three-hourly collections (A3, I3) [s]."
const GEOS_3HOURLY_INTERVAL_SECONDS = 10800.0

"Longitude by which the GMAO (GEOS) cubed sphere is rotated [degrees]."
const GMAO_CS_LONGITUDE_OFFSET_DEG = -10.0

"""
Plausible range of 2 m air temperature in met input [K], an open interval:
readers reject values outside it (or on its ends) as a sign of a wrong variable,
unit or fill value.
"""
const SURFACE_AIR_TEMPERATURE_RANGE = (150.0, 350.0)

"Bound on the magnitude of the surface sensible or latent heat flux in met input; readers reject values at or above it [W m⁻²]."
const SURFACE_HEAT_FLUX_MAX_ABS = 5000.0

export ERA5_NATIVE_LEVEL_COUNT, ERA5_MET_INTERVAL_SECONDS, TM5_CONVECTION_MASS_BASIS_KEY,
       TM5_CONVECTION_SOURCE_KEY, TM5_EC2TM_CONVENTION_KEY, TM5_EC2TM_CONVENTION,
       GEOS_MASS_FLUX_DT_SECONDS, GEOS_MASS_FLUX_CONVENTION_KEY, GEOS_MASS_FLUX_CONVENTION,
       GEOS_MASS_FLUX_FACE_HUMIDITY_KEY, GEOS_NATIVE_BINARY_MARKER_KEY,
       GEOS_MET_INTERVAL_SECONDS, GEOS_3HOURLY_INTERVAL_SECONDS, GMAO_CS_LONGITUDE_OFFSET_DEG,
       SURFACE_AIR_TEMPERATURE_RANGE, SURFACE_HEAT_FLUX_MAX_ABS,
       ECHLEVS_ML137_TROPO34, ECHLEVS_ML137_TROPO34A, ECHLEVS_ML137_66L,
       ECHLEVS_ML137_CFL94, ECHLEVS_ML137_CFL85, ECHLEVS_ML137_FULL,
       ERA5_L137_ECHLEVS_PRESETS
