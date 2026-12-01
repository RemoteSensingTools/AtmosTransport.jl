"""WGS84 normal gravity evaluated at fixed representative geometric layer heights (m, top first)."""
struct WGS84LevelGravity
    heights_m::Vector{Float64}
    function WGS84LevelGravity(heights)
        z = collect(Float64, heights)
        !isempty(z) && all(h -> -1000 <= h <= 120000, z) && issorted(z; rev=true) ||
            throw(ArgumentError("expected top-first geometric heights between -1000 and 120000 m"))
        new(z)
    end
end

# Somigliana surface gravity and the WGS84 second-order normal height expansion.
# The transport mesh's geographic latitude is interpreted as geodetic latitude.
@inline function normal_gravity(lat_deg, height_m)
    s2 = abs2(sind(lat_deg))
    gs = 9.7803253359 * (1 + 0.00193185265241 * s2) / sqrt(1 - 0.00669437999014 * s2)
    f = 1 / 298.257223563
    r = height_m / 6378137
    return gs * (1 - 2 * (1 + f + 0.00344978650684 - 2 * f * s2) * r + 3 * r^2)
end

column_gravity(g::Real, lat) = g
column_gravity(g::WGS84LevelGravity, lat) = normal_gravity.(lat, g.heights_m)

function transport_gravity(raw, nlevel; default = STANDARD_GRAVITY)
    label = get(raw, "transport_gravity", "constant")
    label == "constant" && return default
    label == "wgs84_level" || throw(ArgumentError("unknown transport_gravity: $label"))
    target = get(raw, "gravity_target_kg", nothing)
    target isa Real && !(target isa Bool) && isfinite(target) && target > 0 ||
        throw(ArgumentError("a WGS84 transport archive must declare its dry inventory in kg"))
    heights = get(raw, "gravity_level_heights_m", nothing)
    heights isa AbstractVector || throw(ArgumentError("missing gravity_level_heights_m"))
    law = WGS84LevelGravity(heights)
    length(law.heights_m) == nlevel || throw(DimensionMismatch("gravity profile must match transport levels"))
    return law
end
