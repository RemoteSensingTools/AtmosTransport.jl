# Write the preprocessing and transport-run TOMLs for one variant.
#
#   julia scripts/diagnostics/heritage/geos_flux_2026_make_configs.jl \
#       <checkout> <variant_dir> <start YYYY-MM-DD> <end YYYY-MM-DD>
#
# Preprocessing: the checkout's own
#   config/preprocessing/geosit_c180_dec2021_catrine_f32_fullL72.toml
# (the config the fingering investigation used, see
# scripts/diagnostics/heritage/fingerfix_proto_*.jl and
# config/runs/catrine_geosit_c180_ppm_advonly_co2nat_dec1-5.toml), with only
# [output].directory, [grid].regridder_cache_dir and [vertical].coefficients
# (absolute path into the checkout) changed.
#
# Run: the checkout's own
#   config/runs/catrine_geosit_c180_ppm_advonly_co2nat_dec1-5.toml
# (the "DIRTY" native-GEOS adv-only control of the fingering note), with only
# [input].folder, start/end date and [output].path changed. GPU, Float32, PPM,
# co2_natural (catrine_co2 IC + lmdz_co2 time-varying flux), no diffusion,
# no convection, 3-hourly snapshots.
using TOML

checkout, vdir, d0, d1 = ARGS
checkout = abspath(checkout); vdir = abspath(vdir)
mkpath(joinpath(vdir, "config")); mkpath(joinpath(vdir, "bin")); mkpath(joinpath(vdir, "run"))

pre = TOML.parsefile(joinpath(checkout, "config/preprocessing/geosit_c180_dec2021_catrine_f32_fullL72.toml"))
pre["output"]["directory"] = joinpath(vdir, "bin")
pre["grid"]["regridder_cache_dir"] = joinpath(dirname(vdir), "cache", "cr_regridding")
pre["vertical"]["coefficients"] = joinpath(checkout, "config/geos_L72_coefficients.toml")
open(io -> TOML.print(io, pre; sorted = true), joinpath(vdir, "config", "preprocess.toml"), "w")

run = TOML.parsefile(joinpath(checkout, "config/runs/catrine_geosit_c180_ppm_advonly_co2nat_dec1-5.toml"))
run["input"]["folder"] = joinpath(vdir, "bin")
run["input"]["start_date"] = d0
run["input"]["end_date"] = d1
# Added (not in the repo case): a passive pressure-only tracer with a
# stratospheric vertical gradient, chi = 1e-6 (1 + ln(p / 1 Pa)), no sources;
# IC file <variant_dir>/../inputs/logp_tracer_ic.nc from geos_flux_2026_make_logp_ic.py.
run["tracers"]["logp"] = Dict("init" => Dict("kind" => "file",
    "file" => joinpath(dirname(vdir), "inputs", "logp_tracer_ic.nc"), "variable" => "TRACER"))
run["output"]["path"] =joinpath(vdir, "run", "advonly_co2nat_$(replace(d0, "-" => ""))_$(replace(d1, "-" => "")).nc")
open(io -> TOML.print(io, run; sorted = true), joinpath(vdir, "config", "run.toml"), "w")
println(joinpath(vdir, "config", "preprocess.toml"))
println(joinpath(vdir, "config", "run.toml"))
