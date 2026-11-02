"""Read each EPT's own build record: source LAS CRS, header ranges, post-transform bounds. Metadata only, no points.
Gives per EPT what the build did: vertical shift, unit conversion, horizontal offset from a null tie."""

import json
import math
import os
import re
import sys
import collections
from itertools import islice
from multiprocessing import Pool
import numpy as np
import pandas as pd
import pyproj
import requests
from scan_sources import records

EPT = "https://s3-us-west-2.amazonaws.com/usgs-lidar-public"
WM = pyproj.Transformer.from_pipeline(
    "+proj=pipeline +step +proj=webmerc +lat_0=0 +lon_0=0 +x_0=0 +y_0=0 +ellps=GRS80"
)


def sources(name, k=30):
    """(source key, record) sample from either layout."""
    r = requests.get(f"{EPT}/{name}/ept-sources/list.json", timeout=120)
    if r.ok:
        L = r.json()
        n = len(L)
        first = requests.get(f"{EPT}/{name}/ept-sources/0.json", timeout=120)
        if first.ok:
            # Current sources only: a rebuild can leave stale records in a chunk
            recs = list(enumerate(islice(records(name), 100)))
            if recs:
                return "list", n, recs
    t = requests.get(
        EPT + "/",
        params={"list-type": "2", "prefix": f"{name}/ept-sources/", "max-keys": "1000"},
        timeout=120,
    ).text
    keys = [
        q
        for q in re.findall(r"<Key>([^<]+\.json)</Key>", t)
        if not q.endswith("/list.json")
    ]
    more = "<IsTruncated>true" in t
    idx = np.random.default_rng(0).permutation(len(keys))[:k]
    recs = []
    for i in idx:
        q = requests.get(f"{EPT}/{keys[i]}", timeout=120)
        if q.ok and isinstance(q.json(), dict):
            recs.append((keys[i].split("/")[-1], q.json()))
    return "files", (f"{len(keys)}+" if more else len(keys)), recs


def rec(s):
    m = s.get("metadata") or {}
    m = m.get("readers.las", m)
    return m


def one(row):
    name = row["ept_name"]
    out = {"workunit": row["workunit"], "ept": name}
    try:
        b = requests.get(f"{EPT}/{name}/ept-build.json", timeout=60)
        if b.ok:
            j = b.json()
            out.update(
                software=j.get("version"),
                reproj=j.get("reprojection"),
                trust=j.get("trustHeaders"),
            )
        layout, n, recs = sources(name)
        out.update(layout=layout, n_sources=n, n_read=len(recs))
        if not recs:
            out["status"] = "no_records"
            return out
        vn, hn, gr, tw, un = (
            collections.Counter(),
            collections.Counter(),
            collections.Counter(),
            collections.Counter(),
            collections.Counter(),
        )
        dzmin, dzmax, ratio, dxs, dys, used = [], [], [], [], [], 0
        fs = []
        out_pipe = None
        for key, s in recs:
            m = rec(s)
            out.setdefault(
                "wkt_head",
                (m.get("comp_spatialreference") or m.get("spatialreference") or "")[
                    -420:
                ],
            )
            w = m.get("comp_spatialreference") or m.get("spatialreference") or ""
            bd = s.get("bounds")
            if out_pipe is None and s.get("pipeline"):
                out_pipe = [q for q in s["pipeline"] if "out_srs" in q or "in_srs" in q]
            if not bd or "minz" not in m:
                continue
            g = re.search(r'PROJ4_GRIDS"\s*,\s*"([^"]+)"', w)
            gr[g.group(1).split(",")[0] if g else ""] += 1
            tw["yes" if "TOWGS84" in w else "no"] += 1
            used += 1
            zu = 1.0
            h = None
            if w:
                try:
                    c = pyproj.CRS.from_wkt(w)
                    h = c.sub_crs_list[0] if c.is_compound else c
                    hn[h.name] += 1
                    vn[c.sub_crs_list[1].name if c.is_compound else "none"] += 1
                    if c.is_compound:
                        zu = c.sub_crs_list[1].axis_info[0].unit_conversion_factor
                except Exception:
                    hn["unparsed"] += 1
                    h = None
            else:
                hn["empty"] += 1
                vn["empty"] += 1
            un[round(zu, 4)] += 1
            zr = m["maxz"] - m["minz"]
            f_ = (
                1.0
                if zr <= 0 or abs((bd[5] - bd[2]) / zr - 1) < 0.1
                else (
                    0.3048006
                    if abs((bd[5] - bd[2]) / zr - 0.3048) < 0.02
                    else (bd[5] - bd[2]) / zr
                )
            )
            dzmin.append(bd[2] - m["minz"] * f_)
            dzmax.append(bd[5] - m["maxz"] * f_)
            fs.append(f_)
            if zr > 5:
                ratio.append((bd[5] - bd[2]) / zr)
            if h is not None and h.is_projected:
                x0, x1, y0, y1 = m["minx"], m["maxx"], m["miny"], m["maxy"]
                xs = np.r_[
                    np.linspace(x0, x1, 9),
                    np.full(9, x1),
                    np.linspace(x1, x0, 9),
                    np.full(9, x0),
                ]
                ys = np.r_[
                    np.full(9, y0),
                    np.linspace(y0, y1, 9),
                    np.full(9, y1),
                    np.linspace(y1, y0, 9),
                ]
                lo, la = pyproj.Transformer.from_crs(
                    h, h.geodetic_crs, always_xy=True
                ).transform(xs, ys)
                X, Y = WM.transform(lo, la)
                c_ = math.cos(math.radians(float(np.mean(la))))
                dxs.append(((bd[0] + bd[3]) / 2 - (X.min() + X.max()) / 2) * c_)
                dys.append(((bd[1] + bd[4]) / 2 - (Y.min() + Y.max()) / 2) * c_)

        def st(a):
            a = np.asarray(a, "f8")
            return (
                None
                if not a.size
                else [
                    round(float(np.median(a)), 3),
                    round(float(a.min()), 3),
                    round(float(a.max()), 3),
                ]
            )

        out.update(
            status="ok",
            used=used,
            hcrs=dict(hn),
            vcrs=dict(vn),
            grids=dict(gr),
            towgs=dict(tw),
            z_units={str(k): v for k, v in un.items()},
            dzmin=st(dzmin),
            dzmax=st(dzmax),
            ratio=st(ratio),
            dx=st(dxs),
            dy=st(dys),
            factor=st(fs),
            pipe=out_pipe,
        )
    except Exception as e:
        out["status"] = type(e).__name__ + ": " + str(e)[:120]
    return out


if __name__ == "__main__":
    d = pd.read_csv(
        "3dep_crs_census.csv", comment="#", keep_default_na=False, low_memory=False
    )
    d = d[d.ept_name != ""]
    if sys.argv[1] == "test":
        for w in sys.argv[2:]:
            print(json.dumps(one(d[d.workunit == w].iloc[0].to_dict())), flush=True)
    else:
        o = sys.argv[1]
        seen = (
            {json.loads(line)["workunit"] for line in open(o)}
            if os.path.exists(o)
            else set()
        )
        todo = [
            r
            for r in d[["workunit", "ept_name"]].to_dict("records")
            if r["workunit"] not in seen
        ]
        with Pool(int(sys.argv[2])) as p, open(o, "a") as f:
            for r in p.imap_unordered(one, todo):
                f.write(json.dumps(r) + "\n")
                f.flush()
