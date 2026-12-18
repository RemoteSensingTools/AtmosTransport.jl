#!/usr/bin/env julia
using AtmosTransport.Preprocessing: CombinedCourant, SweepCourant, reschedule_cs_binary
using TOML

function reschedule_files(args)
    length(args) >= 3 || throw(ArgumentError(
        "usage: reschedule_cs_binary.jl policy.toml output_dir input.bin [input2.bin ...]"))
    cfg = TOML.parsefile(first(args))
    all(k -> k in ("criterion", "limit"), keys(cfg)) ||
        throw(ArgumentError("accepted policy keys are criterion and limit"))
    kind = get(cfg, "criterion", "combined")
    policy = if kind == "sweep"
        haskey(cfg, "limit") ? SweepCourant(cfg["limit"]) : SweepCourant()
    elseif kind == "combined"
        haskey(cfg, "limit") && throw(ArgumentError("limit requires criterion = \"sweep\""))
        CombinedCourant()
    else
        throw(ArgumentError("criterion must be combined or sweep"))
    end
    dest = args[2]
    paths = args[3:end]
    length(unique(basename.(paths))) == length(paths) ||
        throw(ArgumentError("input files must have distinct names"))
    mkpath(dest)
    for path in paths
        output = joinpath(dest, basename(path))
        result = reschedule_cs_binary(path, output, policy)
        @info "Verified cubed-sphere schedule" output steps = result.steps peak = result.peak
    end
end

abspath(PROGRAM_FILE) == (@__FILE__) && reschedule_files(ARGS)
