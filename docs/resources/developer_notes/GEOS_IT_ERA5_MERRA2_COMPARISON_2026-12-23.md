# GEOS-IT, ERA5 and MERRA-2 transport on C180, 1-5 December 2021 (2026-12-23)

Two comparisons made with the corrected GEOS flux reader (PR 187): the grid-scale noise
("fingering") of matched advection-only runs, and the difference between GEOS-IT and ERA5
full-physics runs. It follows
[GEOS_NATIVE_MASS_FLUX_CONVENTION_2026-12-19.md](GEOS_NATIVE_MASS_FLUX_CONVENTION_2026-12-19.md)
(the "convention note") and addresses three of the open items of its section 10. Results marked
**(one-off)** come from scripts that were not kept; the scripts of section 10 print the rest.

## 1. Short answer

- **Fingering.** In natural CO2 at 31-193 hPa (layers 31-42), 80-30 S, the grid-scale roughness of
  the GEOS-IT run is 0.89-1.10 times that of ERA5 after 24 h and 0.96-1.09 times after 120 h
  (MERRA-2: 0.98-1.20 and 1.00-1.28). No large excess over two references is left in this case,
  which does not prove that no grid noise is left. Two first-day excesses, of a pressure-only tracer
  at 164-266 hPa and of CO2 in the lowest layers, are unexplained (section 4).
- **The face correction did not remove most of the historical fingering.** In a one-day pair of runs
  it brought the ratio to ERA5 from 1.16-2.17 down to 0.89-1.10. The June 2026 run (older code) was
  3.0-7.2 times as rough as ERA5 at 24 h, so most of the excess had gone earlier; why is unknown.
- **The references are not noise free.** The vertical mass fluxes of MERRA-2 and of ERA5 on 72
  layers carry a steady ripple tied to the cubed-sphere grid, which hardly reaches the tracers.
  GEOS-IT has none.
- **Full physics.** At 120 h GEOS-IT minus ERA5 has a column-mean RMS of 0.23 ppm for total CO2
  (correlation 0.993), 0.066 ppm for fossil CO2 and 0.014 ppt for SF6. At 30-70 N GEOS-IT carries
  12-27 % less tracer up through 700 hPa; a flux diagnosis (section 5) puts this in the
  parameterised convection, not in the resolved mass fluxes.
- **Equator.** From December 2021 to February 2022 GEOS-IT has strong ascent at 10-20 hPa that
  MERRA-2 lacks (as does ERA5 on 1-5 December). It is in the archived data and probably not
  realistic (inferred).
- All of this is one five-day episode in one season; its snapshots are not independent samples.

## 2. Runs, data and commands

The binaries and runs G, M, E and E137 were made from a clean checkout of `main` at 7fabd4729 on the
GEOS C180 cubed sphere (about 0.5 degrees). `<data root>` is the local met archive.

| Label | Binaries | Config in `config/preprocessing/` | Layers | Met window | `flux_kind` | Substeps |
|---|---|---|---|---|---|---|
| G | GEOS-IT native mass fluxes | `geosit_c180_dec2021_catrine_f32_fullL72.toml` | 72 | 1 h | `full_window_mass_amount` | 17-31 |
| M | MERRA-2 winds, 0.5 x 0.625 degrees | `merra2_c180_dec2021_f32.toml` | 72 | 3 h | `substep_mass_amount` | 46-64 |
| E | ERA5 spectral fields on a 0.5 degree grid, remapped to the GEOS 72 layers | `era5_geosit_c180_l72_transport_binary_f32.toml` | 72 | 1 h | `substep_mass_amount` | 16-22 |
| E137 | ERA5 on its native N320 grid and layers | `era5_n320_to_c180_dec2021_catrine_f32.toml` | 137 | 1 h | `substep_mass_amount` | 16-32 |

Two older GEOS-IT runs are controls known to be bad: **B**, one day made just before the face
correction (3ba271854, section 9 of the convention note), and **J**, the five-day run of June 2026,
made from commit 0ba9b195c with uncommitted changes, so that it cannot be regenerated.

**Advection-only runs** (G, M, E): piecewise parabolic (PPM) advection, Float32, no convection or
diffusion, snapshots every 3 h, tracers `co2_natural` (CATRINE initial field, 3-hourly surface flux)
and `logp` = 1e-6 (1 + ln(p / 1 Pa)), which initially depends on pressure only and has no source.
**Full-physics runs** (G, E137): `co2_natural` (monthly-mean flux), `co2_fossil`, `sf6`, `rn222`.
"ERA5" is thus run E in sections 3 and 4 and E137 in section 5, which also differ in roughness.
- GEOS-IT: convection `cmfmc_matrix`; diffusion `geoschem_holtslag_boville_vdiff` with emissions as
  lower boundary condition. Despite the name this is a **local** Kz closure without the
  counter-gradient term of GEOS-Chem, with a background of 0.1 m2/s at all levels
  (`src/Operators/Diffusion/pbl_physics.jl`).
- ERA5: convection `tm5`, diffusion `tm5_dkg` (TM5 exchange coefficients stored in the binary).

Binaries: `scripts/preprocessing/preprocess_transport_binary.jl <config> --start 2021-12-01 --end
2021-12-05`; `logp` start field: `scripts/diagnostics/heritage/geos_flux_2026_make_logp_ic.py`;
runs: `scripts/run_transport.jl <run config>` on one GPU; ERA5 daily snapshots to NetCDF:
`scripts/postprocess/binary_to_netcdf.jl`.

**What was run differs from the configs in `config/runs/`** in the output path, the end date
(2021-12-05; the full-physics configs run to 2021-12-14), and:
- Advection only (`catrine_geosit_c180_ppm_advonly_co2nat_dec1-5.toml`): input folder and file
  pattern of each product, and the `logp` tracer. `route1_dec1-5/era5_advonly_co2nat_dec1-5.toml`
  names the N320 binaries, not those of run E.
- GEOS-IT full physics (`catrine_geosit_c180_v4_fullphys_dec2021_2weeks.toml`): input folder
  `transport_binary_dec2021_catrine_f32_fullL72`; the config has it without `_fullL72`.
- ERA5 full physics (`catrine_era5_n320_c180_tm5diff_dec2021_2weeks.toml`): `scale = 1.0116635` for
  the SF6 surface flux, which the GEOS-IT config has and this one lacks.

**Run checks** (`run_checks.py`). Every five-day run made at 7fabd4729 has 41 snapshots, no
non-finite value, and a total dry air mass constant to 1e-10. (In J the dry air drifts by 2.2e-9 and
is 0.42 % larger.) The global tracer masses of the two full-physics runs agree within 3e-7 (natural
CO2), 9e-7 (SF6) and 2e-8 (fossil CO2, radon) at every snapshot. The total dry air of the 72-layer
ERA5 binaries is 1.0e-5 smaller than in the others.

## 3. Grid-scale roughness of the advection-only runs

**Measure.** R = RMS over cells of (mole fraction minus the mean of its four neighbours), per model
layer, 80-30 S, without the panel edge rows, cells **not** area weighted. Area weights change a
ratio by at most 0.03 for G and M, 0.08 for B, and 0.40 (24 h) or 0.51 (120 h) for J, and no
conclusion. Pressures are layer mid-points at 1000 hPa surface pressure. Single layers are given
because few layers decide a band value: of the mean square of `logp` over layers 37-44, layers 42-44
hold 91-94 % at 24 h and 83-85 % at 120 h (E, G and M; table 3).

Ratio of R to that of ERA5 (`roughness.py`, table 1):

| Tracer, layer | G 24 h | M 24 h | B 24 h | J 24 h | G 120 h | M 120 h | J 120 h |
|---|---|---|---|---|---|---|---|
| `co2_natural` k31, 31 hPa | 0.99 | 1.09 | 1.16 | 2.98 | 1.04 | 1.12 | 5.68 |
| k34, 52 hPa | 0.89 | 1.20 | 1.66 | 5.17 | 0.97 | 1.28 | 4.75 |
| k37, 85 hPa | 0.96 | 0.98 | 1.93 | 7.19 | 1.00 | 1.04 | 3.94 |
| k40, 139 hPa | 1.10 | 1.06 | 2.17 | 6.97 | 1.06 | 1.05 | 3.75 |
| k42, 193 hPa | 1.08 | 1.03 | 1.99 | 5.58 | 1.09 | 1.00 | 4.21 |
| `logp` k31, 31 hPa | 0.47 | 1.17 | 1.97 | - | 0.86 | 1.11 | - |
| k34, 52 hPa | 0.60 | 1.36 | 2.37 | - | 1.02 | 1.14 | - |
| k40, 139 hPa | 1.10 | 1.11 | 3.01 | - | 1.04 | 1.02 | - |
| k42, 193 hPa | 1.59 | 1.05 | 2.27 | - | 1.09 | 1.00 | - |

- At 31 hPa the ratio has little power: B is at 1.16, MERRA-2 at 1.09.
- **Panel edges** (edge row over rows 2-10, 24 h): E 0.93-1.40, G 0.88-1.15, M 0.86-1.43, B
  1.20-3.52.
- **With physics.** R of natural CO2 in the GEOS-IT run hardly changes: full physics over advection
  only is 0.98-1.00 at the five layers after 24 h and 0.91-0.99 after 120 h. The two runs also
  differ in the CO2 surface flux (monthly against 3-hourly).
- **Other measures that flag the bad runs** (table 8; natural CO2, k34-42). The last row is the most
  direct one: the grid-scale field of GEOS-IT agrees with that of ERA5 as well as the field of
  MERRA-2 does. The excess of the bad runs covers 2-20 cells (B at 52 hPa, 10-20 cells: only 1.1).

| Measure | G 24 h | M 24 h | B 24 h | J 24 h | G 120 h | M 120 h | J 120 h |
|---|---|---|---|---|---|---|---|
| spectral amplitude over ERA5, wavelengths 2-20 cells | 0.9-1.2 | 1.0-1.4 | 1.1-2.9 | 2.5-9.6 | 1.0-1.3 | 0.9-1.4 | 2.7-5.4 |
| grid-scale over large-scale gradient, median (ERA5 0.13-0.17; 120 h 0.21-0.23) | 0.13-0.18 | 0.14-0.19 | 0.23-0.26 | 0.42-0.50 | 0.22-0.24 | 0.22-0.26 | 0.46-0.51 |
| correlation of the grid-scale field with ERA5 | 0.51-0.62 | 0.50-0.55 | 0.24-0.31 | 0.03-0.08 | 0.40-0.54 | 0.38-0.55 | -0.01-0.04 |

## 4. What limits this result

**The evidence for the west/south faces** (`face_checks.py`; GEOS-IT raw data, 1, 3 and 5 December,
four 3-hour records a day) comes from data that are not built from the fluxes:

| Test | West/south faces | East/north faces |
|---|---|---|
| Flux predicted from archived winds U, V: RMS misfit, 24 layers, panel interiors | 0.3-1.7 % | 2.8-12.3 % |
| Correlation of the implied vertical motion with archived `OMEGA`, 40 layers with constant pressure (B = 0), off the edges | 0.990-0.997 | 0.749-0.888 |
| same, west/south edge rows; 24 corner cells | 0.975-0.995; 0.911-0.981 | 0.202-0.760; -0.074-0.632 |
| Column convergence minus surface-pressure change, off the edges | 95 Pa/h | 1318 Pa/h |

The wind test uses no divergence and works at all levels. The pressure test is not a closure: the
pressure change itself is only 55 Pa/h.

**`cm` follows the raw fluxes, which tests the pipeline, not the choice of faces.** Down to 177 hPa,
where the layers have constant pressure, `cm` (the air mass moved down through a layer interface)
equals the convergence of the raw `MFXC`/`MFYC` to about 1e-5 of its RMS, and so does `cm` of binary
B on its own, wrong faces (at most 8e-6). At 208-338 hPa `cm` departs by 1.1-3.0 % in G and 13-35 %
in B, because the preprocessing spreads the column residual (last row of the table) over the hybrid
layers by air mass; with this column balance added, the departure falls to 0.1-0.2 % and 0.5-0.8 %.

**Both 72-layer references carry a grid-tied ripple** (`cm_checks.py ripple`; grid-scale part of
`cm`, 80-30 S). Steady share: covariance between times at least 48 h apart over the variance.
Rotation: correlation of the five-day-mean map with itself turned by 90, 180 and 270 degrees about
the Earth's axis; the grid maps onto itself, orography and weather do not. With the turned map
shifted along the rows it is 0.00 +- 0.01.

| Interface | Quantity | E (72 layers) | M | G | E137 |
|---|---|---|---|---|---|
| 28-92 hPa | steady share | 0.27-0.32 | 0.57-0.63 | 0.00-0.02 | 0.02-0.04 |
| same | rotation correlation | 0.55-0.65 | 0.53-0.61 | -0.02-0.01 | 0.06-0.09 |
| 208 hPa | steady share; rotation | 0.18; 0.19 | 0.23; 0.20 | 0.03; 0.01 | 0.19; 0.00 |

The maps of E and M are uncorrelated cell by cell (-0.07 to +0.04 at 9-150 hPa). Inferred, not
tested: the ripple comes from passing winds on a latitude-longitude grid to the cubed sphere, which
the N320 path does not do. The steady part of E137 at 208 hPa is not repeated by the rotation, as
expected of orography. Little of the ripple reaches the tracers: of the grid-scale variance of
natural CO2 and `logp` at 52-139 hPa at most 4 % stays in place after 24 h in E, 7 % in M, 2 % in G
(`roughness.py`, table 10).

**Where GEOS-IT is rougher than ERA5**, 80-30 S unless stated (`roughness.py`, tables 2 and 5-7):
- `logp` at 164-266 hPa on the first day: at 193 hPa the ratio is 1.72 after 3 h, 2.15 after 9 h,
  1.59 after 24 h and 1.09 after 120 h; over all four layers it is 1.3-1.6 at 24 h and 0.9-1.1 at
  120 h. In 15 x 15 cell windows it exceeds 2 on 12.6 % of the cells at 193 hPa, 24 h, and the
  inverse ratio on 1.7 %. At 12-62 hPa ERA5 is the rougher one (0.47-0.60 at 24 h).
- Natural CO2 in the lowest three layers at 24 h: 1.53 times (single layers 1.32-2.06), against 1.14
  for M; at 120 h it is 0.89. The older runs B and J show the same (1.44 and 1.55).
- `logp` above 3 hPa at 24 h: 3.6 times in the tropics, 3.0 at 30-80 N, 1.7 at 80-30 S; and at 5-10
  hPa in the tropics for both tracers, 1.4-1.7. Not examined further.

**In the tropics this roughness follows GEOS-IT's own vertical motion.** At 193 hPa its grid-scale
vertical motion is 2.37 times that of E in the first 3 hours, and `logp` is 2.42 times as rough
after 3 h (`ripple`, third table; `roughness.py`, table 6). At 139-266 hPa the grid-scale part of
`cm` correlates with that of archived `OMEGA` at 0.96-0.97, and the 10 % of cells with the most
convective rain hold 30-39 % of its variance (one-off). Its amplitude is steady (4-5 % variation at
140-220 hPa), its pattern is not (correlation 0.03 after 24 h). Part of the excess is a smooth
reference: at 180 hPa `cm` is 2.31 times as rough as in E but 1.50 times as in E137. Whether these
motions are realistic cannot be told from these data.

**At 80-30 S the excess is open.** At 193 hPa the grid-scale vertical motion of GEOS-IT is 0.92-0.98
times that of E on the first day, while `logp` is 1.6-2.1 times as rough, in structure that the
other runs do not have: at 24 h the part of the grid-scale field shared with neither other run has
an RMS of 1.47 in G, 0.88 in M and 0.81 in E, in units of the RMS of E (`roughness.py`, table 9; G
at 120 h 0.97). At 30-80 N the motion accounts for part of the excess (1.34 against 1.72 after 3 h).
The CO2 excess in the lowest layers is also open.

**`cm` is rougher than archived `OMEGA` because `OMEGA` is smoothed.** At 0.4-193 hPa `cm` is
1.08-1.53 times as rough as `OMEGA` (grid-scale correlation 0.89-0.98, three latitude regions). FV3
filters omega before the output (`del2_cubed` in `model/fv_dynamics.F90`, coefficient 0.18 times the
smallest cell area). One pass of this filter on `cm` brings the ratio to 0.94-1.02 and the
correlation to 0.93-0.998 (`cm_checks.py omega`); a free fit of the coefficient gives 0.170-0.194
(one-off). The build that GMAO runs was not inspected.

## 5. GEOS-IT minus ERA5 with full physics

`sections.py` and `differences.py`; maps weighted with cell area, sections with air mass.

| Tracer, 120 h | Column RMS | Largest | r | Section RMS p > 300 hPa | 100-300 hPa | p < 100 hPa |
|---|---|---|---|---|---|---|
| natural CO2 [ppm] | 0.193 | 3.5 | 0.994 | 0.139 | 0.068 | 0.082 |
| fossil CO2 [ppm] | 0.066 | 3.0 | 0.958 | 0.032 | 0.006 | 0.0002 |
| total CO2 [ppm] | 0.229 | 5.8 | 0.993 | 0.158 | 0.072 | 0.082 |
| SF6 [ppt] | 0.0142 | 0.53 | 0.997 | 0.0056 | 0.0067 | 0.0105 |
| radon [1e-21 mol/mol] | 1.54 | 49 | 0.966 | 0.78 | 0.33 | 0.06 |

- **Start.** At t = 0 natural CO2 differs by 0.006 ppm RMS in the column and by at most 0.015 ppm in
  the sections; the maps at 0 and 120 h correlate at 0.04. The dry air columns differ by 0.4 % RMS,
  by more than 1 % on 2.8 % of the area, and by -7.1 to +8.5 % at worst.
- **Redistribution.** Emission is the same in both runs, and decay removes the same fraction
  everywhere, so it damps column differences but cannot create them: they are horizontal
  redistribution. Averaged over 12 x 12 cells (about 6 degrees) the RMS falls to 46 % for radon and
  56 % for total CO2, over 30 x 30 cells to 25 and 33 %. The best local shift removes 19-35 % of the
  squared difference (null field 7-18 %; one-off). Over the 300 cells with the top quarter of the
  fossil emission the GEOS-IT column enhancement is 0.85-0.88 times that of ERA5 from 12 h on
  (one-off). In the first 12 h, removing convection from both runs does not change the size of the
  column differences (one-off): convection explains the vertical profile below, not the column maps.
- **30-70 N.** GEOS-IT holds more at 700-925 hPa and less at 300-700 hPa, for all four tracers and
  in all 40 snapshots after the start. Box means in per cent of ERA5, with the range over 12-120 h:

| Box, 30-70 N | fossil CO2 120 h | range | radon 120 h | range | natural CO2 120 h |
|---|---|---|---|---|---|
| 300-500 hPa | -33 % | -77 to -29 % | -23 % | -44 to +4 % | -0.24 ppm |
| 500-700 hPa | -5 % | -25 to -1 % | -1 % | -15 to +2 % | -0.07 ppm |
| 300-700 hPa | -16 % | -38 to -14 % | -8 % | -22 to -7 % | -0.16 ppm |
| 700-925 hPa | +8 % | +6 to +13 % | +5 % | +3 to +7 % | +0.22 ppm |

**The upward flux through 700 hPa shows where this arises** (`flux_split.jl`; 30-70 N, mean of 40
snapshots combined with the forcing in the binaries; mole fraction x kg m-2 s-1, GEOS-IT / ERA5).
*Resolved* is the upward air flux times the departure of the mole fraction from its band mean at 700
hPa, so that a net flux of air does not count; the script header defines the other two terms.

| Tracer (unit) | resolved | convection | diffusion | total |
|---|---|---|---|---|
| radon (1e-24) | 28.1 / 22.1 | 5.0 / 18.7 | 5.7 / 3.4 | 38.8 / 44.2 (-12 %) |
| fossil CO2 (1e-9) | 0.70 / 0.53 | 0.19 / 0.55 | 0.07 / 0.03 | 0.96 / 1.11 (-13 %) |
| natural CO2 (1e-9) | 2.05 / 0.04 | 1.47 / 5.33 | 0.56 / 0.19 | 4.08 / 5.56 (-27 %) |
| SF6 (1e-15) | 0.12 / 0.05 | 0.05 / 0.16 | 0.02 / 0.01 | 0.19 / 0.22 (-13 %) |

- Convection accounts for more than the whole deficit: the archived GEOS-IT updraft is 2.4e-3
  against 6.4e-3 kg m-2 s-1 in ERA5 (30-70 N mean, updraft only; the ERA5 downdraft is about 2 % of
  it, one-off). Resolved and diffusive fluxes are larger in GEOS-IT. The boundary-layer depths agree
  only in the mean (677 and 681 m; land 405 and 368 m, ocean 986 and 1038 m, one-off).
- By day, 1-5 December, the total differs by -40, -24, -5, -1 and -13 % for radon and by -35, -19,
  0, -6 and -18 % for fossil CO2. Every day the convective flux is 53-83 % smaller, for all tracers.
- In 12-hour reruns GEOS-IT holds 8 % less radon above 700 hPa than E137 with convection and 7 %
  more without; for fossil CO2 it is 40 % less and 41 % more (one-off). The diagnosed budgets of
  these two tracers above 700 hPa close within about 3 % (one-off).
- In the tropics the sign reverses for natural CO2 and radon (20 S-20 N, 120 h: -0.03 ppm and
  -0.18e-21 at 500-1100 hPa, +0.03 ppm and +0.21e-21 at 100-500 hPa), and so does the convective
  flux through 500 hPa (1.14 / 0.56 and 17.0 / 14.7 in the units of the table, one-off).
- No run exchanged the convective forcing, and the effect of the vertical grid was not isolated.

## 6. Two pitfalls

**Bring both runs onto the same layers before binning in pressure.** Binning 137 and 72 layers, each
stored as one value, onto common pressure layers gives bands of alternating sign that no transport
has made: one ERA5 field, sectioned from its 137 layers and from the 72 GEOS-IT layers, differs for
natural CO2 at t = 0 by 0.017, 0.032 and 0.043 ppm RMS (p > 300, 100-300, p < 100 hPa), where
GEOS-IT minus ERA5 is 0.041 and 0.024 ppm in the last two after 24 h. Section 5 therefore first
aggregates each ERA5 column onto the GEOS-IT layers of the same cell and time, conserving tracer and
air mass (`sections.py --layers-of`). Column means are not affected.

**Read `flux_kind` before comparing `am`, `bm` or `cm` of two binaries.** With
`full_window_mass_amount` (GEOS-IT) the stored value is the amount of the met window; with
`substep_mass_amount` (ERA5, MERRA-2) the window amount is 2 x `steps_per_window_by_window` x the
stored value, 32-128 times here (`docs/src/preprocessing/unified_binary_generation.md`).
`dump_cm.jl` proves the factor for each file: with it, the change of layer mass equals the flux
convergence to 1e-5 to 7e-5.

## 7. Separate findings

**Ascent over the equator at 10-20 hPa in GEOS-IT** (`cm_checks.py ascent`; area-weighted mean over
8 S-8 N, 1-5 December, 1e-4 Pa/s, negative = up):

| Pressure | G `cm` | GEOS-IT `OMEGA` | M `cm` | MERRA-2 `OMEGA` | E `cm` | E137 `cm` |
|---|---|---|---|---|---|---|
| 4-6 hPa | +0.4 | +0.4 | -0.7 | -0.7 | -0.7 | -0.7 |
| 10-20 hPa | -4.1 | -4.1 | -0.2 | -0.2 | 0.0 | 0.0 |
| 15 hPa layer (k27) | -5.0 | -5.0 | 0.0 | 0.0 | 0.0 | 0.0 |

- **In the archive**, not made by the preprocessing. At 10-20 hPa the daily mean is upward on every
  day from 1 December 2021 to 28 February 2022 and halves meanwhile (by month -4.0, -2.5, -2.0).
- **Size.** At 15 hPa the December mean is 2.2 mm/s in GEOS-IT and 0.0 in MERRA-2 (ERA5, from its
  divergence, 0.06, one-off). All eight times of day ascend (1.3-3.6 mm/s), so it is not a tide or a
  sampling effect. The mean over 30 S-30 N is 0.41 mm/s in GEOS-IT, 0.40 in MERRA-2 (ERA5 0.33,
  one-off): a closed cell with return flow at 11-25 degrees (one-off), not more upwelling.
- **Probably not realistic (inferred).** It lies in westerly shear of the quasi-biennial
  oscillation, where ascent should be reduced ([Coy et al.
  2016](https://doi.org/10.1175/JCLI-D-15-0809.1), [Diallo et al.
  2021](https://doi.org/10.5194/acp-21-7515-2021)), and seems tied to a displaced shear zone: the
  December wind of GEOS-IT at 10 hPa is 2.2 m/s where the Singapore soundings give 18.4 and MERRA-2
  21.8 (one-off). It needs 2.3 K/day of heating to keep the temperature in place, which the small
  difference from MERRA-2 (227.0 against 228.0 K) does not suggest. Analysis increments are a
  candidate cause that the archive cannot test. The true value may lie between the products.
- **Effect on tracers.** Over 120 h `logp` rises by 0.11e-6 at 15 hPa in run G, air from 0.7 km
  below, and by less than 0.01e-6 in M and E; 2.2 mm/s over five days is 0.96 km. Natural CO2 at
  10-30 hPa, 10 S-10 N, ends 0.115 ppm above ERA5 with physics (E137) and 0.114 ppm above without
  (E). The ppm values scale with the initial gradient (55-70 % of a one-dimensional estimate,
  one-off); the displacement carries over to other tracers.

**Negative radon and fossil CO2** (`run_checks.py`). Both tracers start at zero and go negative in
both full-physics runs; natural CO2 and SF6 stay positive. The negative radon mass is at most 1.0e-3
(GEOS-IT) and 6.8e-4 (ERA5) of the positive mass, for fossil CO2 at most 7.9e-3 and 6.3e-3. The
lowest fossil value, -26 ppm in ERA5 and -14 ppm in GEOS-IT, is in both runs in the lowest layer at
30.9 N, 121.8 E, next to a cell with 788 and 210 ppm.
- **Cause.** The default PPM limiter undershoots, and overshoots, beside sharp gradients; the
  documented remedy is `[advection] limiter = "cw84"` (`docs/src/config/toml_schema.md`). In 3-hour
  reruns of the GEOS-IT case (one-off) radon is negative at 700-1100 hPa in 5.3 % of the cells as
  run, 6.6 % without convection, 2.0 % without diffusion and in none with `cw84`; negative fossil
  CO2 falls from 7.8e-3 to 2.1e-4 of the positive mass with `cw84` but does not vanish. For ERA5 the
  cause is inferred from the shared scheme.
- **Aloft.** In GEOS-IT 92 % of the negative radon cells at 120 h lie above 100 hPa but hold only 9
  % of the negative mass. Above 30 hPa they are Float32 round-off of the diffusion solver, set off
  by the undershoots (one-off: they vanish without diffusion, and a one-column solve makes them only
  when a negative cell lies below). At 60-100 hPa they reach -1.1e-21 mol/mol, at 13 S above the
  convective outflow, and look like undershoots.

## 8. For users

No observations were used, so a difference does not say which product is right. For this case only:
- **Natural CO2.** With the corrected reader, grid noise is no reason to avoid GEOS-IT fluxes.
- **Tropical stratosphere, about 5-30 hPa.** Compare with another product before using GEOS-IT
  there.
- **Free-tropospheric fossil CO2 and radon, 30-70 N.** The choice between these two set-ups (met
  product, convection, diffusion and layers together) changes them by 8-33 % at 120 h (300-500 and
  300-700 hPa). Between two other commonly used models, differences in column-average CO2 are
  strongly correlated with the differences in convection ([Schuh and Jacobson
  2023](https://doi.org/10.5194/acp-23-6285-2023)).
- **Plumes and tracers that start at zero.** Use `limiter = "cw84"`.

## 9. Not established

- Whether GEOS-IT transport is free of grid noise, and as smooth as the references in another
  season, beyond five days, or for GEOS-FP.
- Why on the first day at 80-30 S `logp` at 164-266 hPa and natural CO2 in the lowest layers are
  rougher with GEOS-IT than with ERA5 and MERRA-2.
- What removed most of the June 2026 fingering before the face correction. The correction itself was
  tested for one day, one region and one product.
- The causes of the grid-tied ripple and of the equatorial ascent, and whether the grid-scale
  vertical motion of GEOS-IT is realistic.
- The convective share of the full-physics differences with exchanged forcing and equal layers.

## 10. Scripts and figures

All in `scripts/diagnostics/heritage/` with the prefix `geos_era5_2026_`; each docstring gives
inputs, options and outputs. `<out>` is a scratch folder; `G`, `M`, `E`, `B`, `J` are the run files
of section 2, `FG` and `FE` the full-physics runs (`FE` a quoted pattern for the daily files;
`flux_split.jl` takes patterns with `{YYYYMMDD}`).

```bash
run() { python3 -I scripts/diagnostics/heritage/geos_era5_2026_$1.py "${@:2}"; }
JL="julia -t8 --project=. scripts/diagnostics/heritage/geos_era5_2026"
export GEOS_IT_ROOT=<data root>/geosit/C180/raw_catrine MERRA2_ROOT=<data root>/merra2/geoschem_0.5x0.625
run run_checks <out>/checks_physics --run G=$FG --run "E=$FE" --negatives rn222 co2_fossil
run run_checks <out>/checks_advection --run G=$G --run E=$E --run M=$M --run B=$B --run J=$J
run roughness <out>/roughness --run E=$E --run G=$G --run M=$M --run B=$B --run J=$J --figures <out>
run roughness <out>/rough_physics --run A=$G --run F=$FG --tracers co2_natural
${JL}_dump_cm.jl <out>/cm_G.nc <GEOS-IT binaries>     # same for M, E and E137; B with --project=<checkout of 3ba271854>
run face_checks <out>/faces --run G=$G --cm west/south=<out>/cm_G.nc east/north=<out>/cm_B.nc
CM="--cm G=<out>/cm_G.nc M=<out>/cm_M.nc E=<out>/cm_E.nc E137=<out>/cm_E137.nc"
for c in ripple omega ascent; do
    run cm_checks $c <out>/$c --grid $G $CM --run G=$G M=$M E=$E --season 20211201 20220228
done
${JL}_flux_split.jl <out>/flux_split $FG <GEOS-IT binaries> <ERA5 daily runs> <N320 binaries>
run sections <out>/G.npz "$FG"; run sections <out>/E.npz "$FE" --layers-of $FG
run differences <out>/fullphys <out>/G.npz <out>/E.npz --labels GEOS-IT ERA5 --figures <out>
ends="--hours 0 120 --tracers co2_natural"             # section 6, then natural CO2 without physics (section 7)
run sections <out>/E_own.npz "$FE" $ends; run sections <out>/E_onto_G.npz "$FE" --layers-of $FG $ends
run differences <out>/layers <out>/E_own.npz <out>/E_onto_G.npz --times 0 120
run sections <out>/adv_G.npz $G $ends; run sections <out>/adv_E.npz $E $ends
run differences <out>/advection <out>/adv_G.npz <out>/adv_E.npz --labels GEOS-IT ERA5 --times 0 120
```

Figures: `roughness.py --figures` draws `roughness_ratio_profiles.png` and `zoom_k37.png` (native
cells at 85 hPa); `differences.py --figures` draws maps and latitude-pressure sections.
