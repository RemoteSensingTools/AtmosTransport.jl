#!/usr/bin/env python3
"""Analytic pressure-only tracer IC for the stratospheric fingering check.

   chi(p) = 1e-6 * (1 + ln(p / 1 Pa))      [mol/mol, dry]

Written as a lat-lon file in the CATRINE IC layout (level/hlevel/latitude/
longitude, hybrid ap/bp with bp = 0 everywhere), so the runtime "file" IC kind
remaps it by absolute pressure (docs/src/config/toml_schema.md, file kinds:
"becomes absolute-pressure mapping where bp = 0"). Every source layer holds the
exact layer mean of chi over its pressure interval, so the remapped model layer
means are those of chi(p) and the field has no horizontal structure except
through the hybrid-layer interfaces (A + B ps) below the pure-pressure levels.
d chi / d ln p = 1e-6 at every height, i.e. the same vertical gradient per
scale height in the stratosphere as in the troposphere.

usage: python3 -I scripts/diagnostics/heritage/geos_flux_2026_make_logp_ic.py <out.nc>
"""
import sys
import numpy as np
from netCDF4 import Dataset

out = sys.argv[1]
# interfaces surface-first like the CATRINE file: 110000 Pa ... 0.5 Pa, then 0
pi = np.concatenate([np.geomspace(110000.0, 0.5, 400), [0.0]])
F = lambda p: p * np.log(p) - p                     # antiderivative of ln p
lo = np.maximum(pi[1:], 1e-300); hi = pi[:-1]        # layer k: [pi[k+1], pi[k]]
mean_lnp = np.empty(len(pi) - 1)
for k in range(len(pi) - 1):
    a, b = pi[k + 1], pi[k]
    if a <= 0.0:                                     # top layer [0, b]: mean ln p = ln b - 1
        mean_lnp[k] = np.log(b) - 1.0
    else:
        mean_lnp[k] = (F(b) - F(a)) / (b - a)
chi = 1e-6 * (1.0 + np.maximum(mean_lnp, 0.0))       # clamp only above 1 Pa (model top)
lat = np.arange(-89.5, 90.0, 1.0); lon = np.arange(0.5, 360.0, 1.0)
ds = Dataset(out, "w")
ds.createDimension("latitude", lat.size); ds.createDimension("longitude", lon.size)
ds.createDimension("level", chi.size); ds.createDimension("hlevel", pi.size)
v = ds.createVariable("latitude", "f8", ("latitude",)); v[:] = lat
v.units = "degrees_north"; v.standard_name = "latitude"
v = ds.createVariable("longitude", "f8", ("longitude",)); v[:] = lon
v.units = "degrees_east"; v.standard_name = "longitude"
v = ds.createVariable("level", "f8", ("level",)); v[:] = np.arange(1, chi.size + 1)
v.standard_name = "Full levels"
v = ds.createVariable("hlevel", "f8", ("hlevel",)); v[:] = np.arange(1, pi.size + 1)
v.standard_name = "Half levels"
v = ds.createVariable("ap", "f8", ("hlevel",)); v[:] = pi; v.units = "Pa"
v.long_name = "Ai coeff in Pi = Ai + Bi.Psurf"
v = ds.createVariable("bp", "f8", ("hlevel",)); v[:] = 0.0; v.units = "1"
v.long_name = "Bi coeff in Pi = Ai + Bi.Psurf"
v = ds.createVariable("TRACER", "f4", ("level", "latitude", "longitude"))
v[:] = np.broadcast_to(chi[:, None, None], (chi.size, lat.size, lon.size))
v.units = "mol mol-1"; v.long_name = "analytic tracer 1e-6*(1+ln(p/1Pa)), layer means"
ds.title = "pressure-only analytic tracer for GEOS flux A/B (stratospheric gradient)"
ds.close()
print(out, chi.min(), chi.max())
