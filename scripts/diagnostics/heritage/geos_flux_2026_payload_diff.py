#!/usr/bin/env python3
"""Per-section payload difference of two cubed-sphere transport binaries of the
same layout (for example the golden pre_geosit_c45 reference and a new build).

  python3 -I scripts/diagnostics/heritage/geos_flux_2026_payload_diff.py <reference.bin> <new.bin>

Reads the raw payload, so it also opens binaries the current reader rejects
(GEOS native binaries written before the mass-flux convention record). For each
section over all windows: relative L2 of the difference, sqrt(sum d^2 / sum ref^2),
and max |d| against max |ref|. Supports the six-section layout m, am, bm, cm, ps,
dm with no geometry block (the GEOS native layout of 2026-12).
"""
import json
import sys
import numpy as np

SECTIONS = ("m", "am", "bm", "cm", "ps", "dm")


def header(path):
    with open(path, "rb") as f:
        head = f.read(64 * 1024 * 1024)
    text = head.split(b"\0", 1)[0].decode()
    h = json.loads(text)
    assert tuple(h["payload_sections"]) == SECTIONS, h["payload_sections"]
    assert h["n_geometry_elems"] == 0
    return h


def section_sizes(h):
    nc, nz, panels = h["Nc"], h["nlevel"], 6
    sizes = {"m": panels * nc * nc * nz, "am": panels * (nc + 1) * nc * nz,
             "bm": panels * nc * (nc + 1) * nz, "cm": panels * nc * nc * (nz + 1),
             "ps": panels * nc * nc, "dm": panels * nc * nc * nz}
    assert sum(sizes.values()) == h["elems_per_window"], (sizes, h["elems_per_window"])
    return sizes


def payload(path, h):
    dtype = {"Float32": "<f4", "Float64": "<f8"}[h["float_type"]]
    data = np.fromfile(path, dtype=dtype, offset=h["header_bytes"])
    assert data.size == h["nwindow"] * h["elems_per_window"], (data.size, h["nwindow"])
    return data.reshape(h["nwindow"], h["elems_per_window"])


ref_path, new_path = sys.argv[1], sys.argv[2]
hr, hn = header(ref_path), header(new_path)
for key in ("Nc", "nlevel", "nwindow", "elems_per_window", "float_type", "header_bytes"):
    assert hr[key] == hn[key], (key, hr[key], hn[key])
sizes = section_sizes(hr)
ref, new = payload(ref_path, hr), payload(new_path, hn)
print(f"reference {ref_path}\nnew       {new_path}\n{hr['nwindow']} windows, C{hr['Nc']}, {hr['nlevel']} levels")
start = 0
for name in SECTIONS:
    stop = start + sizes[name]
    r = ref[:, start:stop].astype(np.float64); n = new[:, start:stop].astype(np.float64)
    d = n - r
    if not d.any():
        print(f"{name:3s} identical")
    else:
        rel = np.sqrt(np.sum(d * d) / np.sum(r * r))
        print(f"{name:3s} relative L2 {rel:.4e}   max |d| {np.abs(d).max():.3e} of max |ref| {np.abs(r).max():.3e}")
    start = stop
