# Drive the checkout's OWN GEOS-CS per-window ingest (read -> native face fluxes
# -> adaptive substeps -> Poisson column balance) for selected windows, exactly
# as `process_day` does with the given preprocessing config, and report what the
# build itself does not log:
#   * pre-balance column dry-air continuity residual  [Pa/h]  (cell, 3x3, 12x12 blocks)
#   * Poisson balance correction per level: RMS(Δ)/RMS(native), max|Δ|/RMS(native)
#   * post-balance residual (must be ~0) and the chosen substep count
#
#   julia --project=<env> scripts/diagnostics/heritage/geos_flux_2026_probe_balance.jl \
#       <preprocess.toml> <YYYY-MM-DD> <out.json> [win ...]
#
# <env> develops the checkout under test; compare two outputs with
# geos_flux_2026_compare_probes.py.
#
# Run from inside the checkout (relative config paths). Internal names used:
#   Preprocessing._native_preprocessing_plan, GEOS.open_reader,
#   GEOS.allocate_window_workspace, GEOS.ingest_window!, GEOS.windows_per_day,
#   workspace fields am_native_v4/bm_native_v4 (pre-balance, base flux scale),
#   am_v4/bm_v4 (balanced, scaled to the chosen steps), m_cur, m_next_target,
#   steps_current, source_steps_per_met.
# If the checkout under test renames any of these the script fails loudly.
using AtmosTransport, Dates, Printf, Statistics, TOML
const P = AtmosTransport.Preprocessing
const G = P.GEOS

cfg_path, datestr, out_json = ARGS[1], ARGS[2], ARGS[3]
wins = length(ARGS) > 3 ? parse.(Int, ARGS[4:end]) : [4, 12, 20]
date = Date(datestr)
cfg = TOML.parsefile(cfg_path)
plan = P._native_preprocessing_plan(cfg)
(; FT, settings, vertical, chain_mass, substep_policy, cm_closure, smooth_iters,
   omega_regularization, global_mass_pin, configured_global_mass_target_kg) = plan
plan.vertical.Nz == plan.vertical.Nz_native ||
    error("probe assumes the identity vertical transform (fullL72)")
const grid = P.build_target_geometry(cfg["grid"], FT)
const Nc = grid.Nc; const Nz = vertical.Nz
const g = Float64(P.STANDARD_GRAVITY)
const A = Float64.(grid.mesh.cell_areas)

reader = G.open_reader(settings, date, FT; seed = nothing, chain_mass = chain_mass,
                       next_day_handle = true, adjacent_omega = false)
nw = G.windows_per_day(reader)
ws = G.allocate_window_workspace(grid, settings, vertical, FT;
        dt_met_seconds = plan.dt_met_seconds, chain_mass = chain_mass,
        adaptive_substeps = substep_policy.adaptive_substeps,
        substep_cfl_target = substep_policy.substep_cfl_target,
        min_steps_per_window = substep_policy.min_steps_per_window,
        max_steps_per_window = substep_policy.max_steps_per_window,
        windows_per_day = nw, global_mass_pin = global_mass_pin,
        global_mass_target_kg = configured_global_mass_target_kg,
        cm_closure = cm_closure, smooth_iters = smooth_iters,
        omega_regularization = omega_regularization)

conv(am, bm, p, i, j, k) = Float64(am[p][i, j, k]) - Float64(am[p][i+1, j, k]) +
                           Float64(bm[p][i, j, k]) - Float64(bm[p][i, j+1, k])

# per-cell column residual [kg per window]: ΔM - (full-window column convergence)
function col_resid(am, bm, m0, m1, fullscale)
    r = ntuple(_ -> zeros(Nc, Nc), 6)
    for p in 1:6, j in 1:Nc, i in 1:Nc
        c = 0.0; dm = 0.0
        for k in 1:Nz
            c += conv(am, bm, p, i, j, k)
            dm += Float64(m1[p][i, j, k]) - Float64(m0[p][i, j, k])
        end
        r[p][i, j] = dm - fullscale * c
    end
    r
end
function rms_block(r, b)                    # area-weighted RMS of block budgets, Pa per window
    M = Nc ÷ b; num = 0.0; den = 0.0
    for p in 1:6, J in 1:M, I in 1:M
        rs = 0.0; as = 0.0
        for j in (J-1)*b+1:J*b, i in (I-1)*b+1:I*b
            rs += r[p][i, j]; as += A[i, j]
        end
        num += as * (rs * g / as)^2; den += as
    end
    sqrt(num / den)
end
facevec(am, bm, k) = vcat([vec(Float64.(am[p][:, :, k])) for p in 1:6]...,
                          [vec(Float64.(bm[p][:, :, k])) for p in 1:6]...)
rms(x) = sqrt(mean(abs2, x))

function main(ws, reader, settings, vertical, plan, wins)
results = Dict{String, Any}("config" => cfg_path, "date" => datestr,
    "checkout" => pkgdir(AtmosTransport), "Nc" => Nc, "Nz" => Nz,
    "dt_met_seconds" => plan.dt_met_seconds, "windows" => Dict{String, Any}())
for win in wins
    t = @elapsed G.ingest_window!(ws, reader, win, grid, settings, vertical)
    steps = ws.steps_current
    fac = ws.source_steps_per_met / steps           # am_v4 = balanced at per-substep scale
    an = ntuple(p -> Float64.(ws.am_native_v4[p]) .* fac, 6)
    bn = ntuple(p -> Float64.(ws.bm_native_v4[p]) .* fac, 6)
    fullscale = 2 * steps
    m0 = ws.m_cur; m1 = ws.m_next_target
    rpre = col_resid(an, bn, m0, m1, fullscale)
    rpost = col_resid(ws.am_v4, ws.bm_v4, m0, m1, fullscale)
    dt_h = plan.dt_met_seconds / 3600
    lev_rel = Float64[]; lev_max = Float64[]; lev_rms_native = Float64[]; lev_rms_delta = Float64[]
    for k in 1:Nz
        f0 = facevec(an, bn, k); f1 = facevec(ws.am_v4, ws.bm_v4, k); d = f1 .- f0
        push!(lev_rms_native, rms(f0)); push!(lev_rms_delta, rms(d))
        push!(lev_rel, rms(d) / rms(f0)); push!(lev_max, maximum(abs, d) / rms(f0))
    end
    # Per-level continuity before/after the balance, in Pa per hour (kg*g/A/dt):
    #   dm_k   = m_next - m_cur                     (dry-mass tendency of the layer)
    #   hc_k   = full-window horizontal convergence (2*steps*conv)
    #   R_k    = dm_k - hc_k = cm[k] - cm[k+1]      (the net vertical-flux convergence the
    #            diagnosed cm must supply; at B = 0 layers dm_k ~ 0, so R_k ~ -hc_k and
    #            physically equals (omega_top - omega_bot) A/g dt)
    #   rough  = RMS(R_k - 3x3 mean of R_k) over panel-interior cells (grid-scale part)
    lev = Dict{String, Vector{Float64}}(n => Float64[] for n in
        ("dm", "hconv_pre", "R_pre", "R_pre_rough", "hconv_post", "R_post", "R_post_rough"))
    toPa(x, i, j) = x * g / A[i, j] / dt_h
    for k in 1:Nz
        s_dm = 0.0; s_hp = 0.0; s_rp = 0.0; s_hq = 0.0; s_rq = 0.0; n = 0
        Rp = ntuple(_ -> zeros(Nc, Nc), 6); Rq = ntuple(_ -> zeros(Nc, Nc), 6)
        for p in 1:6, j in 1:Nc, i in 1:Nc
            dm = Float64(m1[p][i, j, k]) - Float64(m0[p][i, j, k])
            hp = fullscale * conv(an, bn, p, i, j, k)
            hq = fullscale * conv(ws.am_v4, ws.bm_v4, p, i, j, k)
            Rp[p][i, j] = toPa(dm - hp, i, j); Rq[p][i, j] = toPa(dm - hq, i, j)
            s_dm += toPa(dm, i, j)^2; s_hp += toPa(hp, i, j)^2; s_hq += toPa(hq, i, j)^2
            s_rp += Rp[p][i, j]^2; s_rq += Rq[p][i, j]^2; n += 1
        end
        rough(R) = sqrt(mean(abs2, [R[p][i, j] - mean(@view R[p][i-1:i+1, j-1:j+1])
                                    for p in 1:6 for j in 2:Nc-1 for i in 2:Nc-1]))
        push!(lev["dm"], sqrt(s_dm / n)); push!(lev["hconv_pre"], sqrt(s_hp / n))
        push!(lev["R_pre"], sqrt(s_rp / n)); push!(lev["hconv_post"], sqrt(s_hq / n))
        push!(lev["R_post"], sqrt(s_rq / n))
        push!(lev["R_pre_rough"], rough(Rp)); push!(lev["R_post_rough"], rough(Rq))
    end
    allf0 = vcat([facevec(an, bn, k) for k in 1:Nz]...)
    allf1 = vcat([facevec(ws.am_v4, ws.bm_v4, k) for k in 1:Nz]...)
    tot_rel = rms(allf1 .- allf0) / rms(allf0)
    w = Dict{String, Any}("steps" => steps,
        "pre_resid_Pa_per_h" => Dict("cell" => rms_block(rpre, 1) / dt_h,
                                     "3x3" => rms_block(rpre, 3) / dt_h,
                                     "12x12" => rms_block(rpre, 12) / dt_h),
        "post_resid_Pa_per_h_cell" => rms_block(rpost, 1) / dt_h,
        "balance_rel_rms_all_levels" => tot_rel,
        "balance_rel_rms_per_level" => lev_rel,
        "balance_maxabs_over_rms_per_level" => lev_max,
        "native_rms_per_level_kg_per_substep" => lev_rms_native,
        "balance_delta_rms_per_level_kg_per_substep" => lev_rms_delta,
        "level_continuity_Pa_per_h" => lev,
        "elapsed_s" => t)
    results["windows"][string(win)] = w
    @printf("win %2d steps=%3d  pre-balance resid [Pa/h]: cell %.1f 3x3 %.1f 12x12 %.1f | post %.3e | balance RMS(Δ)/RMS = %.4f | max over levels of per-level rel %.4f (k=%d)  [%.1fs]\n",
            win, steps, w["pre_resid_Pa_per_h"]["cell"], w["pre_resid_Pa_per_h"]["3x3"],
            w["pre_resid_Pa_per_h"]["12x12"], w["post_resid_Pa_per_h_cell"], tot_rel,
            maximum(lev_rel), argmax(lev_rel), t)
    println("   per-level RMS(Δ)/RMS(native) k=1(TOA)..$Nz every 6: ",
            join([@sprintf("k%d:%.4f", k, lev_rel[k]) for k in 1:6:Nz], " "),
            @sprintf(" k%d:%.4f", Nz, lev_rel[Nz]))
    println("   per-level RMS [Pa/h] dm | hconv_pre | R_pre (rough) | R_post (rough), every 6 levels:")
    for k in [1:6:Nz; Nz]
        @printf("     k%2d  %9.3f  %9.3f  %9.3f (%9.3f)  %9.3f (%9.3f)\n", k, lev["dm"][k],
                lev["hconv_pre"][k], lev["R_pre"][k], lev["R_pre_rough"][k],
                lev["R_post"][k], lev["R_post_rough"][k])
    end
end
    return results
end
results = main(ws, reader, settings, vertical, plan, wins)
open(out_json, "w") do io
    # minimal JSON writer (no JSON3 dependency in the env)
    function j(x)
        x isa AbstractDict ? "{" * join(["\"$(k)\": " * j(v) for (k, v) in x], ", ") * "}" :
        x isa AbstractVector ? "[" * join(j.(x), ", ") * "]" :
        x isa AbstractString ? "\"" * x * "\"" :
        x isa Real ? (isfinite(x) ? repr(Float64(x)) : "null") : "\"$(x)\""
    end
    print(io, j(results))
end
println("wrote ", out_json)
