"""Measured probe of every EPT-backed workunit. Read-only, resumable, one row per workunit."""

import json
import math
import os
import re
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

S3 = "https://prd-tnm.s3.amazonaws.com"
ONE = "StagedProducts/Elevation/1m/Projects/"
EPT = "https://s3-us-west-2.amazonaws.com/usgs-lidar-public"
LPC = "StagedProducts/Elevation/LPC/Projects/"
OUT = "probe_all.jsonl"
DIRS = {}


def tiles(directory):
    if directory in DIRS:
        return DIRS[directory]
    keys, tok = [], None
    while True:
        p = {"list-type": "2", "prefix": f"{ONE}{directory}/TIFF/", "max-keys": "1000"}
        if tok:
            p["continuation-token"] = tok
        t = requests.get(S3 + "/", params=p, timeout=120).text
        keys += re.findall(r"<Key>([^<]+\.tif)</Key>", t)
        m = re.search(r"<NextContinuationToken>([^<]+)", t)
        if not m:
            break
        tok = m.group(1)
    DIRS[directory] = keys
    return keys


def nearest(keys, lon, lat, n=3):
    out = []
    for k in keys:
        m = re.search(r"USGS_(?:1[Mm]_(\d+)_|1[Mm]_|one_meter_)x(\d+)y(\d+)", k)
        if not m:
            continue
        z, x, y = int(m[1]) if m[1] else int((lon + 180) // 6) + 1, int(m[2]), int(m[3])
        e, nn = pyproj.Transformer.from_crs(4326, 32600 + z, always_xy=True).transform(
            lon, lat
        )
        out.append((math.hypot(x * 1e4 + 5e3 - e, y * 1e4 - 5e3 - nn), k))
    return [k for _, k in sorted(out)[:n]]


def null_pair(zone):
    # Null datum tie spelled out: PROJ's EPSG route from 3857 to a NAD83 UTM code can chain NADCON grids.
    f = "+proj=webmerc +lat_0=0 +lon_0=0 +x_0=0 +y_0=0 +ellps=GRS80"
    u = f"+proj=utm +zone={zone} +ellps=GRS80"
    return pyproj.Transformer.from_pipeline(
        f"+proj=pipeline +step +inv {f} +step {u}"
    ), pyproj.Transformer.from_pipeline(f"+proj=pipeline +step +inv {u} +step {f}")


def ept_ground(name, x0, x1, y0, y1):
    p = pdal.Pipeline(
        json.dumps(
            [
                {
                    "type": "readers.ept",
                    "filename": f"{EPT}/{name}/ept.json",
                    "bounds": f"([{x0},{x1}],[{y0},{y1}])",
                    "threads": 2,
                },
                {"type": "filters.range", "limits": "Classification[2:2]"},
            ]
        )
    )
    p.execute()
    if not p.arrays or not len(p.arrays[0]):
        return None
    a = p.arrays[0]
    return a[:: max(1, len(a) // 4000)]


def cop30_diff(X, Y, Z, lon, lat):
    """Median EPT minus COP30, sampling each point from its own one-degree cell."""
    L = pyproj.Transformer.from_crs(3857, 4326, always_xy=True).transform(X, Y)
    lo, la = np.asarray(L[0]), np.asarray(L[1])
    Z = np.asarray(Z, "f8")
    diffs = []
    for cell in {(int(math.floor(a)), int(math.floor(b))) for a, b in zip(lo, la)}:
        m = (np.floor(lo) == cell[0]) & (np.floor(la) == cell[1])
        ln, lt = cell
        n = f"Copernicus_DSM_COG_10_{'N' if lt >= 0 else 'S'}{abs(lt):02d}_00_{'E' if ln >= 0 else 'W'}{abs(ln):03d}_00_DEM"
        with rasterio.open(
            f"/vsicurl/https://copernicus-dem-30m.s3.amazonaws.com/{n}/{n}.tif"
        ) as c:
            v = np.array([q[0] for q in c.sample(zip(lo[m], la[m]))], "f8")
            nd = c.nodata
        ok = np.isfinite(v) if nd is None else (v != nd) & np.isfinite(v)
        diffs.append(Z[m][ok] - v[ok])
    d = np.concatenate(diffs)
    return float(np.median(d))


def towgs84(r):
    try:
        link = r["lpc_link"].split("Staged/Elevation/LPC/Projects/")[1].strip("/")
        t = requests.get(
            f"{S3}/{LPC}{link}/{r['workunit']}.vpc",
            headers={"Range": "bytes=0-30000"},
            timeout=60,
        ).text
        m = re.search(r'proj:wkt2":"(.*?)"\s*,\s*"', t)
        if not m:
            return ""
        q = re.search(r"TOWGS84\[([^\]]*)\]", m.group(1))
        return q.group(1) if q else "absent"
    except Exception:
        return ""


def probe(r, k=8, half=150.0):
    res = {
        k_: r[k_]
        for k_ in (
            "workunit",
            "ept_name",
            "ept_software",
            "wesm_realization",
            "header_realization",
            "onemeter_dir",
            "onemeter_join",
            "lpc_category",
            "lon",
            "lat",
            "geoid",
        )
    }
    t0 = time.time()
    res["towgs84"] = towgs84(r)
    if r["lon"] == "" or r["lat"] == "":
        res["status"] = "no_position"
        return res
    lon, lat = float(r["lon"]), float(r["lat"])
    res["n_geoid"] = None
    try:
        res["n_geoid"] = round(float(geodesy.navd88_offset(lon, lat)), 2)
    except Exception as e:
        res["n_geoid_err"] = type(e).__name__
    per, xs, ys, zs, zts = [], [], [], [], []
    cand = nearest(tiles(r["onemeter_dir"]), lon, lat) if r["onemeter_dir"] else []
    for key in cand:
        src = rasterio.open(f"/vsicurl/{S3}/{key}")
        b = src.bounds
        epsg = src.crs.to_epsg()
        if not epsg or not 26901 <= epsg <= 26923:
            res["tile_crs"] = str(epsg)
            continue
        from3857, to3857 = null_pair(epsg % 100)
        rng = np.random.default_rng(0)
        res["tile"] = key.split("/")[-1]
        for i in range(k * 3):
            if len(per) >= k:
                break
            e = rng.uniform(b.left + 300, b.right - 300)
            n = rng.uniform(b.bottom + 300, b.top - 300)
            (x0, x1), (y0, y1) = zip(
                *[to3857.transform(e + s * half, n + s * half) for s in (-1, 1)]
            )
            a = ept_ground(r["ept_name"], x0, x1, y0, y1)
            if a is None:
                continue
            E, N = from3857.transform(a["X"], a["Y"])
            Z = a["Z"].astype("f8")
            W = (
                from_bounds(
                    E.min() - 3, N.min() - 3, E.max() + 3, N.max() + 3, src.transform
                )
                .round_offsets()
                .round_lengths()
            )
            d = src.read(1, window=W, masked=True).astype("f8").filled(np.nan)
            if d.shape[0] < 3 or d.shape[1] < 3 or np.isnan(d).all():
                continue
            tf = src.window_transform(W)
            gy, gx = np.gradient(d, abs(tf.e), tf.a)
            gy = -gy
            fx = (E - tf.c) / tf.a - 0.5
            fy = (N - tf.f) / tf.e - 0.5
            c0 = np.floor(fx).astype(int)
            r0 = np.floor(fy).astype(int)
            ok = (c0 >= 0) & (r0 >= 0) & (c0 < d.shape[1] - 1) & (r0 < d.shape[0] - 1)
            c0, r0, tx, ty, Z2, X2, Y2 = (
                c0[ok],
                r0[ok],
                fx[ok] - c0[ok],
                fy[ok] - r0[ok],
                Z[ok],
                a["X"][ok],
                a["Y"][ok],
            )
            zt = (
                d[r0, c0] * (1 - tx) * (1 - ty)
                + d[r0, c0 + 1] * tx * (1 - ty)
                + d[r0 + 1, c0] * (1 - tx) * ty
                + d[r0 + 1, c0 + 1] * tx * ty
            )
            G = np.c_[gx[r0, c0], gy[r0, c0]]
            dz = Z2 - zt
            f = np.isfinite(dz) & np.isfinite(G).all(1)
            if f.sum() < 100:
                continue
            per.append((G[f], dz[f]))
            zs.append(Z2[f])
            zts.append(zt[f])
            xs.append(X2[f])
            ys.append(Y2[f])
        if per:
            break
    if per:
        Gs = np.vstack([q[0] for q in per])
        D = np.concatenate([q[1] for q in per])
        med = np.median(D)
        nmad = 1.4826 * np.median(abs(D - med))
        res.update(
            n=int(D.size),
            windows=len(per),
            dz_tile=round(float(med), 3),
            nmad=round(float(nmad), 3),
            slope_med=round(float(np.median(np.hypot(*Gs.T))), 3),
        )

        def fit(idx):
            G = np.vstack([per[i][0] for i in idx])
            Dz = np.concatenate([per[i][1] for i in idx])
            keep = abs(Dz - np.median(Dz)) < max(4 * nmad, 0.5)
            return np.linalg.lstsq(
                np.c_[G[keep], np.ones(keep.sum())], Dz[keep], rcond=None
            )[0][:2]

        sol = fit(range(len(per)))
        res.update(fit_x=round(float(sol[0]), 3), fit_y=round(float(sol[1]), 3))
        if len(per) > 2:
            j = np.array(
                [fit([q for q in range(len(per)) if q != i]) for i in range(len(per))]
            )
            se = np.sqrt((len(per) - 1) / len(per) * ((j - j.mean(0)) ** 2).sum(0))
            res.update(se_x=round(float(se[0]), 3), se_y=round(float(se[1]), 3))
        allz, allt = np.concatenate(zs), np.concatenate(zts)
        if np.ptp(allt) > 5:
            res["z_scale"] = round(float(np.polyfit(allt, allz, 1)[0]), 4)
        X, Y, Z = np.concatenate(xs)[::50], np.concatenate(ys)[::50], allz[::50]
    else:
        X, Y, Z = [], [], []
        zone = int((lon + 180) // 6) + 1
        from3857, to3857 = null_pair(zone)
        e0, n0 = pyproj.Transformer.from_crs(
            4326, 32600 + zone, always_xy=True
        ).transform(lon, lat)
        rng = np.random.default_rng(0)
        hits = 0
        for i in range(k * 3):
            if hits >= k:
                break
            e = e0 + rng.uniform(-4000, 4000)
            n = n0 + rng.uniform(-4000, 4000)
            (x0, x1), (y0, y1) = zip(
                *[to3857.transform(e + s * half, n + s * half) for s in (-1, 1)]
            )
            a = ept_ground(r["ept_name"], x0, x1, y0, y1)
            if a is None:
                continue
            hits += 1
            X.append(a["X"][::50])
            Y.append(a["Y"][::50])
            Z.append(a["Z"][::50])
        if not hits:
            res["status"] = "no_ground_points"
            res["t"] = round(time.time() - t0, 1)
            return res
        X, Y, Z = map(np.concatenate, (X, Y, Z))
        res["windows"] = hits
    try:
        res["dz_cop30"] = round(cop30_diff(X, Y, np.asarray(Z, "f8"), lon, lat), 2)
    except Exception as e:
        res["cop30_err"] = type(e).__name__
    res["t"] = round(time.time() - t0, 1)
    res["status"] = "ok"
    return res


def safe(r):
    try:
        return probe(r)
    except Exception as e:
        return {"workunit": r["workunit"], "status": f"{type(e).__name__}: {e}"[:200]}


if __name__ == "__main__":
    d = pd.read_csv(
        "3dep_crs_census.csv", comment="#", keep_default_na=False, low_memory=False
    )
    d = d[d.ept_name != ""]
    seen = set()
    if os.path.exists(OUT):
        seen = {json.loads(line)["workunit"] for line in open(OUT)}
    todo = [dict(r) for _, r in d.iterrows() if r["workunit"] not in seen]
    print("todo", len(todo), "of", len(d), flush=True)
    with (
        Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as pool,
        open(OUT, "a") as out,
    ):
        for i, res in enumerate(pool.imap_unordered(safe, todo), 1):
            out.write(json.dumps(res) + "\n")
            out.flush()
            if i % 25 == 0:
                print(i, time.strftime("%H:%M:%S"), res.get("t"), flush=True)
