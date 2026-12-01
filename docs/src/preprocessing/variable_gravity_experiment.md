# An ERA5 cubed-sphere gravity experiment

Run this paired transport experiment from the repository root. Both runs use the same meteorology, initial mole fractions, physics configuration and OCO-2 soundings. The second run changes the dry-air inventory, horizontal mass transfers and the vertical transfers required for continuity. The July 1 example uses the CATRINE C30/L66 archive with TM5 convection and precomputed diffusion.

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
export GRAVITY_MET=/path/to/era5_c30_transport_20220701_float32.bin
export GRAVITY_OCO2=/path/to/OCO2_b11.2_10sec_GOOD_r2.nc4
export GRAVITY_OUTPUT="$PWD/gravity-test/control"
julia -t auto --project=. scripts/run_transport.jl config/examples/era5_c30_gravity_smoke.toml

julia -t auto --project=. scripts/preprocessing/variable_gravity_cs.jl \
    --heights pressure-altitude "$PWD/gravity-test/met" "$GRAVITY_MET"
export GRAVITY_MET="$PWD/gravity-test/met/era5_c30_transport_20220701_float32.bin"
export GRAVITY_OUTPUT="$PWD/gravity-test/variable"
julia -t auto --project=. scripts/run_transport.jl config/examples/era5_c30_gravity_smoke.toml
```

Match the two sounding files by ID. Compare the sampled dry air mass per unit area, interface pressures, and `co2_blob_ak_column`. For `co2_uniform_ak_column`, the paired difference checks consistency. With a nonuniform retrieval prior and a nonunit averaging kernel, even a uniform 400 ppm model profile can yield a different retrieved value. The example uses dry pressure interfaces because this C30 archive lacks humidity. For quantitative OCO-2 work, use a humidity-bearing archive and `pressure_basis = "total"`.

## Gravity and mass closure

The converter reads a fixed-gravity, dry, format-v4 cubed-sphere archive with forward endpoint mass differences and horizontal mass amounts per half substep. It applies WGS84 normal gravity at cell centres and at the great-circle midpoint of each unique face. Mesh latitude is treated as geodetic latitude. For a source mass or face amount in kg the multiplier is `9.80665 / g(latitude, height)`. The transformation acts on archived horizontal transfers, which already include the source preprocessing balance. It then runs the package's column Poisson correction, vertical-flux diagnosis, replay and positivity checks on the stored precision and substep schedule.

Each level has one representative geometric height shared by all columns and times. Select `--heights latitude` to evaluate gravity at sea level, `--heights pressure-altitude` for a reference profile, or pass a whitespace-delimited file containing one geometric height in metres per level, top first. The reference profile uses `z = -7000 log(p_mid / 101325)`, with arithmetic layer midpoints on the source hybrid grid at 101325 Pa surface pressure. Orography and the evolving atmospheric temperature profile are omitted in these first experiments.

The first adjusted endpoint sets a dry mass target in kg. Every endpoint is normalized to this inventory and the largest fractional adjustment is recorded in the header. Give all daily files in chronological order in one call. To continue in another job, pass the previous output header's `gravity_target_kg` via `--target-kg`. To isolate spatial redistribution at a common total air mass, supply the control dry inventory in kg explicitly. Input files remain usable for the control. Each output is published under the original basename after checks pass.

The ordinary transport runner consumes the resulting archives. The sounding and site sampler reads the gravity profile from the binary and uses the sampled cell's latitude for pressure and hypsometric height. OCO-2 retrieval input pressures, priors and averaging kernels are supplied by the retrieval file. When building inversion column meteorology in Julia, pass `gravity = AtmosTransport.Parameters.transport_gravity(reader.header.raw_header, reader.header.nlevel)` to `AtmosTransport.Adjoints.CSObservationColumnMet` so point placement and retrieval weights use the same law.

This experiment holds archived surface pressure, convection forcing, precomputed diffusion and the source reanalysis dynamics fixed. Parameterizations that diagnose their own coefficients retain their existing physical constants. It tests transport and sampling sensitivity to the pressure-to-mass conversion. It does not generate a new meteorological analysis or resolve time-varying three-dimensional heights.
