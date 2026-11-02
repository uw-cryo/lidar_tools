"""Second vertical pass: EPT ground points against the USGS 1/3 arc-second DEM (NAVD88, bare earth).
Windows are placed on real points from the EPT root node, so strips and sparse polygons cannot miss.
Read-only, resumable. Usage: probe13.py WORKERS OUT [workunit-list-file]"""

import json
import os
import sys
import time
from multiprocessing import Pool
import numpy as np
import pandas as pd
import pdal
import pyproj
import rasterio
import requests
from rasterio.windows import from_bounds
from lidar_tools import geodesy

EPT = "https://s3-us-west-2.amazonaws.com/usgs-lidar-public"
S13 = "https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/13/TIFF/current"
# Null tie: EPT 3857 coordinates are the source realization relabeled.
TO_LL = pyproj.Transformer.from_pipeline(
    "+proj=pipeline +step +inv +proj=webmerc +lat_0=0 +lon_0=0 +x_0=0 +y_0=0 +ellps=GRS80"
)


def read(name, bounds=None, res=None, ground=False):
    s = {"type": "readers.ept", "filename": f"{EPT}/{name}/ept.json", "threads": 2}
    if bounds:
        s["bounds"] = "([%f,%f],[%f,%f])" % bounds
    if res:
        s["resolution"] = res
    st = [s] + (
        [{"type": "filters.range", "limits": "Classification[2:2]"}] if ground else []
    )
    p = pdal.Pipeline(json.dumps(st))
    p.execute()
    return p.arrays[0] if p.arrays and len(p.arrays[0]) else None


def ref_sample(lon, lat):
    """Bilinear 1/3 arc-second heights; NaN where no tile or nodata."""
    out = np.full(lon.size, np.nan)
    cells = set(zip(np.floor(lon).astype(int), np.floor(lat).astype(int)))
    used = 0
    for lo, la in cells:
        m = (np.floor(lon) == lo) & (np.floor(lat) == la)
        ns = "n" if la + 1 >= 0 else "s"
        ew = "w" if lo < 0 else "e"
        t = f"{ns}{abs(la + 1):02d}{ew}{abs(lo):03d}"
        try:
            src = rasterio.open(f"/vsicurl/{S13}/{t}/USGS_13_{t}.tif")
        except rasterio.errors.RasterioIOError:
            continue
        used += 1
        with src:
            W = (
                from_bounds(
                    lon[m].min() - 3e-4,
                    lat[m].min() - 3e-4,
                    lon[m].max() + 3e-4,
                    lat[m].max() + 3e-4,
                    src.transform,
                )
                .round_offsets()
                .round_lengths()
            )
            d = (
                src.read(1, window=W, masked=True, boundless=False)
                .astype("f8")
                .filled(np.nan)
            )
            tf = src.window_transform(W)
        fx = (lon[m] - tf.c) / tf.a - 0.5
        fy = (lat[m] - tf.f) / tf.e - 0.5
        c = np.floor(fx).astype(int)
        r = np.floor(fy).astype(int)
        ok = (c >= 0) & (r >= 0) & (c < d.shape[1] - 1) & (r < d.shape[0] - 1)
        v = np.full(c.size, np.nan)
        tx, ty = fx[ok] - c[ok], fy[ok] - r[ok]
        c2, r2 = c[ok], r[ok]
        v[ok] = (
            d[r2, c2] * (1 - tx) * (1 - ty)
            + d[r2, c2 + 1] * tx * (1 - ty)
            + d[r2 + 1, c2] * (1 - tx) * ty
            + d[r2 + 1, c2 + 1] * tx * ty
        )
        out[m] = v
    return out, used


def probe(r, k=8, half=150.0):
    t0 = time.time()
    name = r["ept_name"]
    res = {"workunit": r["workunit"], "ept_name": name}
    info = requests.get(f"{EPT}/{name}/ept.json", timeout=60).json()
    b = info["boundsConforming"]
    res["ept_bounds"] = [round(x, 1) for x in b]
    span = max(info["bounds"][3] - info["bounds"][0], 1.0)
    root = read(name, res=span / 256)
    if root is None:
        res["status"] = "empty_root"
        return res
    g = root[root["Classification"] == 2]
    res["root_n"] = int(root.size)
    res["root_ground"] = int(g.size)
    lo, la = TO_LL.transform(root["X"], root["Y"])
    res["root_lon"] = round(float(np.median(lo)), 4)
    res["root_lat"] = round(float(np.median(la)), 4)
    pts = g if g.size >= 20 else root
    proxy = g.size < 20
    res["ground_proxy"] = bool(proxy)
    idx = np.random.default_rng(0).permutation(pts.size)[: k * 3]
    meds, ns, Ns, ds, zs, zr, hit = [], [], [], [], [], [], 0
    for i in idx:
        if hit >= k:
            break
        x, y = float(pts["X"][i]), float(pts["Y"][i])
        a = read(
            name, bounds=(x - half, x + half, y - half, y + half), ground=not proxy
        )
        if a is None:
            continue
        if proxy:  # no class 2: lowest return per 30 m cell, excluding class 7 noise
            a = a[a["Classification"] != 7]
            if not a.size:
                continue
            key = (a["X"] // 30).astype("i8") * 100000 + (a["Y"] // 30).astype("i8")
            o = np.lexsort((a["Z"], key))
            a = a[o][np.r_[True, key[o][1:] != key[o][:-1]]]
        a = a[:: max(1, a.size // 2000)]
        lon, lat = TO_LL.transform(a["X"], a["Y"])
        lon, lat = np.asarray(lon), np.asarray(lat)
        Z = a["Z"].astype("f8")
        v, used = ref_sample(lon, lat)
        f = np.isfinite(v)
        if f.sum() < 20:
            continue
        hit += 1
        d = Z[f] - v[f]
        ds.append(d)
        zs.append(Z[f])
        zr.append(v[f])
        meds.append(float(np.median(d)))
        ns.append(int(f.sum()))
        try:
            Ns.append(
                float(geodesy.navd88_offset(float(lon[f].mean()), float(lat[f].mean())))
            )
        except Exception as e:
            res["n_geoid_err"] = type(e).__name__
    res["windows"] = hit
    if not hit:
        res["status"] = "no_reference"
        res["t"] = round(time.time() - t0, 1)
        return res
    D = np.concatenate(ds)
    med = float(np.median(D))
    res.update(
        n=int(D.size),
        dz13=round(med, 3),
        nmad13=round(1.4826 * float(np.median(abs(D - med))), 3),
        win_med=[round(q, 2) for q in meds],
    )
    if Ns:
        res.update(
            n_geoid=round(float(np.median(Ns)), 2), win_geoid=[round(q, 2) for q in Ns]
        )
    Zc, Rc = np.concatenate(zs), np.concatenate(zr)
    if np.ptp(Rc) > 5:
        res["z_scale13"] = round(float(np.polyfit(Rc, Zc, 1)[0]), 4)
    res["t"] = round(time.time() - t0, 1)
    res["status"] = "ok"
    return res


def safe(r):
    try:
        return probe(r)
    except Exception as e:
        return {"workunit": r["workunit"], "status": f"{type(e).__name__}: {e}"[:200]}


if __name__ == "__main__":
    workers, out = int(sys.argv[1]), sys.argv[2]
    d = pd.read_csv(
        "3dep_crs_census.csv", comment="#", keep_default_na=False, low_memory=False
    )
    d = d[d.ept_name != ""]
    if len(sys.argv) > 3:
        d = d[d.workunit.isin(open(sys.argv[3]).read().split())]
    seen = (
        {json.loads(line)["workunit"] for line in open(out)}
        if os.path.exists(out)
        else set()
    )
    todo = [dict(r) for _, r in d.iterrows() if r["workunit"] not in seen]
    print("todo", len(todo), flush=True)
    with Pool(workers) as pool, open(out, "a") as f:
        for i, res in enumerate(pool.imap_unordered(safe, todo), 1):
            f.write(json.dumps(res) + "\n")
            f.flush()
            if i % 25 == 0:
                print(i, time.strftime("%H:%M:%S"), res.get("t"), flush=True)
