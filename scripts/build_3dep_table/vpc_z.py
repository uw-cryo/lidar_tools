"""Published LAZ heights without reading LAZ: per-file Z range in the .vpc against the 1/3 arc-second DEM over the same box."""

import json
import re
import sys
import os
import numpy as np
import pandas as pd
import pyproj
import rasterio
import requests
from rasterio.windows import from_bounds

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe13 import S13

S3 = "https://prd-tnm.s3.amazonaws.com"
LPC = "StagedProducts/Elevation/LPC/Projects/"


def head(url, nbytes=3_000_000):
    r = requests.get(url, headers={"Range": f"bytes=0-{nbytes}"}, timeout=120)
    return r.text if r.status_code in (200, 206) else ""


def dem_minmax(lo0, la0, lo1, la1):
    la, lo = int(np.floor((la0 + la1) / 2)), int(np.floor((lo0 + lo1) / 2))
    t = f"n{la + 1:02d}w{abs(lo):03d}"
    with rasterio.open(f"/vsicurl/{S13}/{t}/USGS_13_{t}.tif") as s:
        W = (
            from_bounds(
                max(lo0, s.bounds.left),
                max(la0, s.bounds.bottom),
                min(lo1, s.bounds.right),
                min(la1, s.bounds.top),
                s.transform,
            )
            .round_offsets()
            .round_lengths()
        )
        d = s.read(1, window=W, masked=True).compressed()
    return (float(d.min()), float(d.max()), d.size) if d.size > 25 else None


def check(x, k=10):
    w = x["workunit"]
    link = x["lpc_link"].split("LPC/Projects/")[1].strip("/")
    t = head(f"{S3}/{LPC}{link}/{w}.vpc")
    bb = re.findall(r'"proj:bbox":\s*\[([^\]]+)\]', t)
    m = re.search(r'"proj:wkt2":\s*"((?:[^"\\]|\\.)*)"', t)
    if not bb or not m:
        return {"workunit": w, "status": "no_vpc"}
    crs = pyproj.CRS.from_wkt(json.loads('"' + m.group(1) + '"'))
    h = crs.sub_crs_list[0] if crs.is_compound else crs
    zu = (
        crs.sub_crs_list[1].axis_info[0].unit_conversion_factor
        if crs.is_compound
        else 1.0
    )
    to = pyproj.Transformer.from_crs(h, 4269, always_xy=True)
    bb = [list(map(float, b.split(","))) for b in bb]
    bb = [b for b in bb if len(b) == 6]
    idx = np.random.default_rng(0).permutation(len(bb))[:k]
    lo, hi = [], []
    for i in idx:
        b = bb[i]
        try:
            (a0, a1), (b0, b1) = to.transform([b[0], b[3]], [b[1], b[4]])
            r = dem_minmax(a0, b0, a1, b1)
        except Exception:
            continue
        if r:
            lo.append(b[2] * zu - r[0])
            hi.append(b[5] * zu - r[1])
    if not lo:
        return {"workunit": w, "status": "no_compare", "crs": crs.name}
    return {
        "workunit": w,
        "status": "ok",
        "crs": crs.name,
        "z_unit": zu,
        "items": len(lo),
        "dzmin": round(float(np.median(lo)), 2),
        "dzmax": round(float(np.median(hi)), 2),
        "dzmin_spread": round(float(np.ptp(lo)), 2),
    }


if __name__ == "__main__":
    d = pd.read_csv(
        "3dep_crs_census.csv", comment="#", keep_default_na=False, low_memory=False
    )
    for w in sys.argv[1:]:
        print(check(d[d.workunit == w].iloc[0]), flush=True)
