# GEOS native mass fluxes: FV3 west/south faces, total air (2026-12-19)

This note records the evidence for how the GEOS native preprocessor reads
`MFXC`/`MFYC` since 2026-12-19, the measurements behind the figures quoted in
the code, the manual and the changelog, and what is not established.

**Summary.** `MFXC[i, j, k]` is the flux through the **west** face of cell
`(i, j)` and `MFYC[i, j, k]` through its **south** face (FV3 storage); a panel's
east/north edge faces are the west/south faces of the neighbouring panel. Both
are **total-air** fluxes. Before this change the preprocessor put them on the
east/north faces, one cell off, and treated them as dry. Binaries of the GEOS
native preprocessor now record `geos_mass_flux_convention =
"fv3_west_south_total_air_to_dry_v1"`, and opening one without it fails.

## 1. Source evidence

Line numbers are at the refs named, re-checked with `git show <ref>:<path>`:

- **FV3 dycore**, geoschem/GFDL_atmos_cubed_sphere at `643f3c4`
  (`geos/v1.0.0-84-g643f3c4`, the `fvdycore` submodule of the FVdycoreCubed
  commit below):
  - `model/dyn_core.F90:222-223`: the accumulated mass fluxes are declared
    `mfx(is:ie+1, js:je, npz)` and `mfy(is:ie, js:je+1, npz)` (line 221 is the
    comment "The Flux capacitors"; 225-226 declare `cx`/`cy`).
  - `model/sw_core.F90:1056-1057`: `delp(i,j) = delp(i,j) +
    ((fx(i,j)-fx(i+1,j))+(fy(i,j)-fy(i,j+1)))*rarea(i,j)`, so `fx(i,j)` is the
    west face of cell `(i, j)`, positive towards `+i`.
  - `tools/init_hydro.F90:296-300`: the dry surface pressure is
    `Σ delp · (1 − Σ_{water species} q)`, so `delp` carries all water species.
  - `model/fv_mapz.F90:672-673`: the accumulated `mfx` is remapped from the
    Lagrangian to the Eulerian levels with `map1_ppm` (see section 6).
- **GEOS FV3 interface**, geoschem/FVdycoreCubed_GridComp at `348620f`
  (`v1.0.4-338-g348620f`, branch `gchp/main`):
  - `FV_StateMod.F90:3095-3111` (`fv_fillMassFluxes`): the export is
    `FV_Atm(1)%mfx(isc:iec, jsc:jec, :)`, the west faces only.
  - `FV_StateMod.F90:3157-3174`: GEOS's own vertical-flux diagnostic fills
    `xfx(iec+1)` from the east halo buffer (`gridtype=CGRID_NE`) and takes the
    convergence `xfx(i) − xfx(i+1) + yfx(j) − yfx(j+1)`.
  - `DynCore_GridCompMod.F90:4334-4338`: `fillMassFluxes` then
    `FILLOUT3r8(export, 'MFX', ...)`, with no humidity factor.

  This is the GEOS-Chem fork; GMAO's own GEOS-IT and GEOS-FP builds were not
  inspected.
- **GCHP**, geoschem/GCHP at tag `14.8.1`,
  `src/GCHP_GridComp/GCHPctmEnv_GridComp/`:
  - `GCHPctmEnv_GridCompMod.F90` (standard, MAPL2): lines 1016-1019
    `MFX_EXPORT = MFX_EXPORT * ( 1.d0 - SPHU0_EXPORT )`, under
    `CORRECT_MASS_FLUX_FOR_HUMIDITY` (default 1, lines 569-579). The
    multiplication came with PR #577 (merge `defa43e`, first in 14.8.1); 14.8.0
    divides (line 1410).
  - `GCHPctmEnv_GridCompMod.mapl3.F90`: still divides, `MFX_out = MFX_out / (
    1.d0 - SPHU1_out )` (lines 375-379), with the switch default `.false.`
    (lines 210-214).
  - `SPHU0` is the humidity at the start of the transport step.

## 2. Data used and commands

- GEOS-IT C180: `/home/cfranken/data/AtmosTransport/met/geosit_c180/raw_catrine/`,
  2021-12-01 (`CTM_A1`, `CTM_I1`, `A3dyn`), and 2021-12-02 for the last endpoint.
- GEOS-FP C720: `/home/cfranken/data/AtmosTransport/met/geosfp_c720/raw/20211201/`
  (`tavg_1hr_ctm_c0720_v72`, `inst_1hr_ctm_c0720_v72`).
- Column residuals by cell class and the balance correction (section 3):

  ```bash
  julia --project=. scripts/diagnostics/geos_native_flux_residuals.jl \
      /home/cfranken/data/AtmosTransport/met/geosit_c180/raw_catrine 2021-12-01 4 12 20
  ```

- Per-seam residuals and the GEOS-FP comparison (section 4): scratch scripts
  `/temp1/cfranken/claude-tmp/at-geos-flux-fix-scratch/seam_check.jl`
  (logs `seam_it_w12.log`, `seam_fp_w12.log` there), not committed.
- Physics review (sections 4, 5, 7): scratch scripts and logs in
  `/temp1/cfranken/claude-tmp/at-geos-flux-review-physics/` (`seam_test.py`,
  `seam_profile.py`, `fp_lag.py`, `strat_test.py`, `qrule.py`, `corners.py`),
  not committed. Code review: `/temp1/cfranken/claude-tmp/at-geos-flux-review-code/`
  (`seam_check.jl`, `mutate.jl`).
- Basis ratio (section 5): `/temp1/cfranken/claude-tmp/mfxc-basis/mfxc_basis_test.py`,
  result `test2_results.json`, not committed.

## 3. Column residual before the balance (GEOS-IT C180, 2021-12-01)

Output of `scripts/diagnostics/geos_native_flux_residuals.jl` (section 2),
identical to the first measurement with a scratch version of the script.

Residual: change of the dry column mass over the window minus the
column-integrated horizontal convergence, area-weighted RMS in Pa/h, over
interior cells, cells on one west/south or east/north panel edge, and the 24
panel-corner cells. Balance: RMS(Δflux)/RMS(flux) of the column balance
(`balance_cs_column_mass_fluxes!`), with max|Δflux|/RMS(flux) in brackets.
(a) east/north faces, total air (the reading before this change); (b)
west/south faces, total air; (c) west/south, dry, `"centered"`; (d) west/south,
dry, `"gchp_cell"`.

| Window | Case | All | Interior | Edge W/S | Edge E/N | Corner | Balance |
|---|---|---|---|---|---|---|---|
| 4 | (a) | 1459.8 | 1417.9 | 4088.9 | 1476.4 | 5265.1 | 0.0259 [1.409] |
| 4 | (b) | 102.0 | 100.1 | 193.3 | 169.1 | 383.8 | 0.0011 [0.078] |
| 4 | (c) | 101.6 | 99.7 | 192.9 | 168.5 | 385.8 | 0.0010 [0.082] |
| 4 | (d) | 101.7 | 99.8 | 194.0 | 169.4 | 390.3 | 0.0010 [0.081] |
| 12 | (a) | 1472.4 | 1430.1 | 4143.7 | 1455.2 | 4753.1 | 0.0259 [1.287] |
| 12 | (b) | 104.4 | 103.4 | 160.1 | 144.6 | 159.5 | 0.0033 [0.068] |
| 12 | (c) | 103.7 | 102.8 | 159.7 | 143.6 | 162.4 | 0.0032 [0.066] |
| 12 | (d) | 103.8 | 102.8 | 160.6 | 144.3 | 166.1 | 0.0032 [0.066] |
| 20 | (a) | 1508.4 | 1472.3 | 3933.5 | 1486.3 | 4824.8 | 0.0263 [1.525] |
| 20 | (b) | 101.6 | 100.4 | 170.5 | 145.9 | 81.3 | 0.0018 [0.075] |
| 20 | (c) | 101.0 | 99.8 | 170.3 | 145.5 | 81.2 | 0.0016 [0.075] |
| 20 | (d) | 101.1 | 99.9 | 171.2 | 146.1 | 79.9 | 0.0016 [0.074] |

The largest single-cell residual is 52–65 × 10³ Pa/h in (a) and about
3.3 × 10³ Pa/h in (b)–(d). Corner statistics cover 24 cells only.

## 4. Seams and corners

- **Discrimination of the seam mapping** (physics review, `seam_it_w12.log`,
  C180 window 12, east/north-side edge-row RMS per seam over the 12 seams): the
  code's mapping 25–232 Pa/h; a one-cell along-edge offset 3,342–8,833; a
  flipped sign 77,473–257,255; a flipped reversal 34,950–208,951. The interior
  RMS is 109.6 Pa/h. The same test on GEOS-FP C720 window 12
  (`seam_fp_w12.log`): the code's mapping 122–2,180 Pa/h against 4,829–9,400
  (offset), 313,985–1,032,309 (sign) and 139,475–833,749 (reversal), interior
  555.5 Pa/h.
- **Per seam, this work** (`at-geos-flux-fix-scratch/seam_it_w12.log`, C180
  window 12, edge cells 2..Nc−1): with the west/south reading every seam lies
  at 30–363 Pa/h (interior 110.9); the east/north reading gives 672–6,062.
- **Corners** (physics review, `corners.log`, 72 corner cells): GEOS-IT median
  |R| 21 Pa/h, 90th percentile 160, max 1,798 (interior median 16); GEOS-FP
  median 431, 90th percentile 1,841, max 7,536 (interior median 51).
- **Edge rows** are 1.5–1.9 times the interior on GEOS-IT (section 3). By row
  distance from the seam (`seam_profile_it.log`) the excess is spread over many
  rows on some seams (for example P2N/P3S, P3E/P4W) and absent on others
  (P4E/P6S, P4N/P5S). Its cause is not established.

## 5. Air basis and the face-humidity rule

- **Ratio test** (`mfxc-basis/test2_results.json`, GEOS-IT C180):
  `MFXC / (CX · DELP · A)`, with `DELP` the archived total-air thickness,
  binned by face humidity, stays within 0.12 % of 1 up to q = 0.025; a dry-air
  flux would be 2.5 % lower there.
- **"Dry" means vapour-free.** `DELP · (1 − qv)` and `F · (1 − q̂)` remove water
  vapour only, as GCHP does; condensate stays in. The physics reviewer reads
  `init_hydro.F90:296-300` as bounding the condensate share at about 1e-5 to
  1e-4 of the air mass; this note did not check that magnitude.
- **Face rule sensitivity** (physics review, `qrule.log`, per level): the
  per-cell divergence differs between `"centered"` and `"gchp_cell"` by at
  most 0.34 Pa/h, between centered and upwind by at most 0.46 Pa/h, and between
  centered and GCHP's rule with the start-of-window humidity by at most
  0.55 Pa/h, against a per-level divergence signal of 88.6–314.3 Pa/h at the
  levels where q matters (levels 0–25 from the surface). Section 3 shows the
  same: (c) and (d) differ by at most 0.1 Pa/h in the all-cell and interior
  RMS (by up to 4.5 Pa/h over the 24 corner cells).

## 6. GEOS-FP C720

- GEOS-FP `tavg_1hr_ctm` files label `MFXC` with units `Pa m+2 s-1`, but the
  values are 450 s step amounts: the steps per hour fitted from the pressure
  tendency (`N_rev`, physics review `seam_fp_w12.log`) are 7.79–7.89, close to
  3600/450 = 8 (GEOS-IT 7.91–7.99, `seam_it_w12.log`).
- The per-cell residual is larger on GEOS-FP and falls with block size
  (physics review, block RMS in Pa/h): GEOS-FP 561 / 328 / 60 / 37 / 17 / 8 at
  0.25 / 1 / 4 / 6 / 12 / 30 C180 cells; GEOS-IT 112 / 51 / 32 / 18 / 11 at
  1 / 4 / 6 / 12 / 30 C180 cells. At 12 C180 cells and above the two agree;
  the GEOS-FP excess is at the grid scale.
- With the old reading (this work, `seam_fp_w12.log`, window 12) the GEOS-FP
  interior residual is 1530.6 Pa/h; with west/south faces 563.9 Pa/h.
- `fp_lag.log` (physics review): pairing the tavg fluxes with the pressure
  change one hour earlier or later raises the block-24 residual from about 37
  to 44–45 Pa/h, so the reader's window alignment is the best of the three.
- Cause of the grid-scale excess: not established. One candidate is the
  Lagrangian → Eulerian remap of the accumulated `mfx` with the intensive
  `map1_ppm` (`fv_mapz.F90:672-673`), which does not conserve the column sum
  of an extensive flux; this is not tested.

## 7. Stratosphere (GEOS-IT C180, 2021-12-01, A3dyn 00–03 UTC)

Physics review, `strat_test.log`: the interface mass flux implied by the
horizontal fluxes and the layer thickness change at the pure-pressure levels
(top 40 layers, bottom edge 150.4 hPa), compared with archived `OMEGA`:

- correlation 0.988–0.997 with west/south faces against 0.759–0.900 with
  east/north faces (every third layer, as printed in the log). Over all 40
  layers, recomputed for this note from the reviewer's `strat_profiles.npz`:
  0.988–0.997 against 0.759–0.910;
- the old reading added a spurious vertical mass flux: RMS(w_EN − w_WS) /
  RMS(w_WS) is 45–77 % over the 40 layers (computed for this note from
  `strat_profiles.npz`).

This removes a grid-scale vertical-flux error in the stratosphere. For its
effect on transported tracers see section 9.

## 8. Golden delta (`pre_geosit_c45`)

The golden case `pre_geosit_c45` (GEOS-IT C180 → C45, full L72, Float32,
2021-12-01) against the shared reference `/temp1/cfranken/goldens/ref_current`
(recorded at 4719a724), run with the code of the review round that added this
note:

```bash
TMPDIR=<scratch on /temp1> CUDA_VISIBLE_DEVICES= julia --project=. test/golden/run_goldens.jl \
    check /temp1/cfranken/goldens/ref_current <new> --cases=pre_geosit_c45
```

`check` reports `DIFFERS`, as expected; the reference is not replaced.

- Header: new keys `geos_mass_flux_convention` and
  `geos_mass_flux_face_humidity`; `steps_per_window_by_window` all 8 instead
  of 9 in windows 4 and 7 (`steps_per_window` 8 vs 9, `time_step_schedule`
  `"constant"` vs `"per_window"`); `balance_correction_rms_relative`
  0.0230 → 0.00186, `balance_correction_max_level_rms_relative`
  0.0593 → 0.00484, `balance_correction_max_abs_kg` 6.36e11 → 8.30e10;
  `column_closure_residual_to_tolerance_max` 0.0144 → 0.00130,
  `column_closure_projected_residual_max_kg` 6.09e6 → 3.00e5,
  `column_closure_booked_residual_max_kg` 1.55e7 → 1.13e7,
  `column_closure_cm_residual_to_tolerance_max` 0.0327 → 0.0326,
  `flux_fidelity_amount_seconds_max` 3600.00024 → 3600.00009.
- Payload, per section over all 24 windows (relative L2 of the difference,
  max |Δ| against max |reference|): `m`, `ps` and `dm` bit-identical; `am`
  6.40e-2 (4.95e12 of 3.14e13 kg); `bm` 6.42e-2 (4.49e12 of 2.81e13); `cm`
  0.550 (2.21e13 of 5.72e13). Windows 4 and 7 also change the per-substep
  scale of `am`/`bm` through their step count.
- The filled configs differ only in the output and cache paths.

## 9. Transport A/B (one day)

Run by the coordinating session; numbers from its outputs in
`/temp1/cfranken/claude-tmp/geos-flux-validation/compare_base_vs_fix/`
(`binaries_20211201.txt`, `probes_20211201.txt`, `runs.txt`,
`low_layers_co2_natural.txt`) and `omega_check/`; scratch, not durable.

**Set-up.** GEOS-IT C180, full L72, Float32, 2021-12-01, one day. Base =
`origin/main` 3ba271854, fix = e50a9a559 (before the load-time gate of this
note). Preprocessing: `config/preprocessing/geosit_c180_dec2021_catrine_f32_fullL72.toml`
with only output and cache paths changed. Transport:
`config/runs/catrine_geosit_c180_ppm_advonly_co2nat_dec1-5.toml` cut to one
day (advection only, PPM, GPU, 3-hourly snapshots, `co2_natural`), plus a
pressure-only tracer `logp = 1e-6 · (1 + ln(p / 1 Pa))` without sources, which
starts with essentially no horizontal structure in the stratosphere. A
repeated base run is bit-identical, so every difference comes from the
binaries. Commands, per variant (`base`, `fix`) and then the comparison:

```bash
V=/temp1/cfranken/claude-tmp/geos-flux-validation
$V/scripts/run_variant.sh <checkout> <label> 2021-12-01   # env, config, build, inspect, probe, run
#   build:  julia -t8 --project=$V/env/<label> scripts/preprocessing/preprocess_transport_binary.jl \
#               $V/<label>/config/preprocess.toml --day 2021-12-01
#   probe:  julia -t8 --project=$V/env/<label> $V/scripts/probe_balance.jl \
#               $V/<label>/config/preprocess.toml 2021-12-01 $V/<label>/probe_20211201.json 3 6 9 12 15 18 21 24
#   run:    CUDA_VISIBLE_DEVICES=1 flock /temp1/cfranken/goldens/gpu1.lock \
#               julia --threads=2 --project=$V/env/<label> scripts/run_transport.jl $V/<label>/config/run.toml
$V/scripts/compare.sh base fix 2021-12-01
#   compare_binaries.jl, daymean_cm.jl, compare_probes.py, compare_runs.py (with the
#   June 2026 native-GEOS, MERRA-2 and ERA5 Dec 1-5 runs as references)
```

The tracer metric is the grid-scale roughness |Lap|RMS of
`scripts/diagnostics/heritage/finger_era5_vs_geos.py`, over the southern
hemisphere (lat < −30°) unless stated. Bands on L72 at ps = 1000 hPa:
pure-pressure layers k1–41 (0.01–177 hPa), stratosphere k1–36 (< 80 hPa),
UTLS k37–44 (85–266 hPa), troposphere k45–72.

**Preprocessing (8 probed windows), base → fix.**
- Pre-balance column residual per cell 1465–1542 → 98–104 Pa/h; over 3×3
  blocks 1029–1065 → 58–62; over 12×12 blocks 364–384 → 11–17.
- Balance correction, relative RMS 0.026 → 0.0010–0.0032. Pure-pressure
  levels are untouched in both (about 3e-8, by design of the hybrid weights);
  UTLS 0.0118 → 0.00085; troposphere 0.0447 → 0.0031; largest level, k72,
  0.064 → 0.0046. Header `balance_correction_rms_relative` (sampled)
  0.0278 → 0.00204.
- Substeps per window: day sum 466 → 447, maximum 22 → 20; build time
  443 s → 389 s.
- Difference between the binaries: horizontal fluxes 5 % of the flux RMS at
  pure-pressure levels, 6 % in the UTLS, 8 % in the troposphere; `cm` 75–83 %
  of the `cm` RMS in every band.

**Diagnosed `cm` against archived A3dyn `OMEGA`.** Method: the binary `cm`
averaged to layer mid-points and compared with the layer `OMEGA`, windows 1–3
of 2021-12-01 against A3dyn record 1, B = 0 levels only, band means (source
`/temp1/cfranken/claude-tmp/geos-flux-validation/omega_check/omega_method_check.txt`,
script `scripts/omega_method_check.py` there). Averaging the layer `OMEGA` to
interfaces instead is a pitfall: archived `OMEGA` is already close to the
layer mean of the interface flux, so that compares `cm` with a 1-2-1
vertically filtered copy of itself and understates the agreement. An earlier
comparison by that method pointed the same way (fix better than base); its
levels are not quoted.
- Fix binary: correlation 0.994 (0.988–0.997 per level), RMS ratio to
  `OMEGA` 1.03, grid-scale (roughness) ratio 1.24.
- Base binary: correlation 0.818, RMS ratio 1.11, grid-scale ratio 1.71
  (the raw fluxes read on east/north faces: 0.818 / 1.11 / 1.64).
- The fix binary's `cm` equals the `cm` implied by the raw west/south fluxes to
  3.9e-6 of its RMS (correlation 1.0000) at every B = 0 interface: substep
  scaling, Float32, the dry conversion and the global mass pin change nothing
  measurable there. This agrees with the raw-flux measurement of section 7.
- The remaining grid-scale ratio of 1.24 is the same in the raw fluxes and the
  binary, so it belongs to the source data (flux-implied against archived
  `OMEGA`), not to the pipeline.

**Tracers at 24 h, base → fix (ratio fix/base).**
- `co2_natural`: pure-pressure 1.67e-8 → 1.01e-8 (0.61); stratosphere
  1.11e-8 → 7.5e-9 (0.68); UTLS 5.05e-8 → 2.79e-8 (0.55); troposphere
  1.075e-7 → 1.031e-7 (0.96). The levels that change most are k34–41
  (52–164 hPa), ratio 0.49–0.55. Tropics: pure-pressure 0.48, UTLS 0.70,
  troposphere 0.96. Northern hemisphere: pure-pressure 0.56, UTLS 0.55,
  troposphere 0.83.
- `logp`: pure-pressure 6.14e-9 → 2.14e-9 (0.35); stratosphere 0.35; UTLS
  0.58; troposphere 0.63; k19–29 (3–22 hPa) 0.19–0.20; tropics pure-pressure
  0.46; northern hemisphere pure-pressure 0.47.
- The fix is lower at all eight frames from 3 h on, in all three regions and
  every stratosphere and UTLS band, and the gap grows (UTLS, SH: base
  2.24e-8 → 5.05e-8 over the day, fix 1.88e-8 → 2.79e-8).
- June 2026 runs with older code, same date and metric, SH UTLS at 24 h:
  native GEOS 1.57e-7, MERRA-2 4.20e-8, ERA5 2.0e-8. Current main (base,
  5.05e-8) is already about three times below the June native-GEOS run, for
  reasons not identified; the fix (2.79e-8) lies between the June ERA5 and
  MERRA-2 values.
- `co2_natural` column-mean difference between the runs at 24 h: RMS 2.4e-7
  mole fraction (0.24 ppm), max 4.8e-6, growing from 8.5e-8 at 3 h. Total mass
  differs by −2.6e-9 relative.

**Worse with the fix (all small).**
- Binary roughness index `r_vdiv`: about 2 % higher in the UTLS (0.286 →
  0.292, higher in all 24 windows) and up to 7 % at k26–33 (12–44 hPa); lower
  in the troposphere (0.390 → 0.367).
- `co2_natural` roughness in the lowest three layers, ratio fix/base over
  the eight 3-hourly frames (source `compare_base_vs_fix/low_layers_co2_natural.txt`):
  SH k72 1.013–1.072 (mean 1.044, higher in 8 of 8 frames), SH k71 mean 1.042
  (7 of 8), SH k70 mean 1.002 (4 of 8); tropics no clear change (means
  1.00–1.01); NH lower with the fix, k70 mean 0.897 (0 of 8 higher), k71 0.921
  (0 of 8), k72 0.963 (2 of 8). So a small, consistent increase only in the SH
  at k71–72 (about +4 %) and a decrease in the NH. The difference field is not
  white grid noise (Laplacian-to-standard-deviation ratio 0.53–0.73 against
  about 1.12 for white noise) and is correlated (+0.36 to +0.69) with where
  the surface-flux signal has built up. Whether the fix's near-surface field
  is more or less right there is not determined.
- Positivity maximum 0.948 → 0.950 (at the 0.95 gate in both, by
  construction of the substep choice). Worst replay error 7.49e-8 → 7.98e-8
  relative.

**Not established by this A/B.** One day only, no multi-day run. Current main
does not reproduce the June native-GEOS fingering level, so the A/B does not
show how much of that historical artefact the face shift caused. GEOS-FP
transport was not run. Bit-reproducibility of the build was not tested.

## 10. Not established

- The cause of the GEOS-IT edge-row excess (section 4) and of the GEOS-FP
  grid-scale residual (section 6).
- Whether a residual SH-UTLS artefact remains after the correction: the
  one-day A/B (section 9) shows lower grid-scale roughness, but a multi-day
  run is needed, and the June 2026 fingering level is not reproduced by
  current main.
- Why flux-implied `cm` is 1.24 times as rough as archived `OMEGA` at the
  B = 0 levels (section 9), a property of the source data.
- Whether the slightly rougher near-surface `co2_natural` field in the SH with
  the fix (section 9) is more or less right.
- The motivation and thresholds of the `pressure_fixer`, `moisture_filtered`
  and OMEGA closures, which were built around the old residual; their
  behaviour is unchanged.
- GCHP's time treatment (start-of-step `SPHU0`) is not reproduced by
  `"gchp_cell"`, which uses the window mean.
- GMAO's own GEOS builds were not inspected (section 1).
- Existing GEOS native binaries, including those named by `config/runs/`,
  must be regenerated; the reader rejects them.
