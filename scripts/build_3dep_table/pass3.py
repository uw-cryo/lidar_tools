"""Follow-up for rows the first pass could not class: EPT Z in meters and in feet against the 1/3 DEM, and published LAZ Z range against the DEM."""

import json
import os
import sys
from multiprocessing import Pool
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe13 import read, ref_sample, TO_LL
from vpc_z import check

FT = 0.3048006096
d = pd.read_csv(
    "3dep_crs_census.csv", comment="#", keep_default_na=False, low_memory=False
)
P = {}
for line in open("probe13.jsonl"):
    r = json.loads(line)
    P[r["workunit"]] = r


def nm(a):
    m = np.median(a)
    return 1.4826 * float(np.median(abs(a - m)))


def diag(w):
    r = P[w]
    x = d[d.workunit == w].iloc[0]
    out = {"workunit": w, "ept": r["ept_name"]}
    try:
        out["vpc"] = check(x.to_dict())
    except Exception as e:
        out["vpc"] = {"status": type(e).__name__ + str(e)[:80]}
    if not r.get("n"):
        return out
    try:
        root = read(
            r["ept_name"], res=max(r["ept_bounds"][3] - r["ept_bounds"][0], 1.0) / 256
        )
        g = root[root["Classification"] == 2]
        proxy = g.size < 20
        pts = g if not proxy else root
        Z, R = [], []
        for i in np.random.default_rng(0).permutation(pts.size)[:16]:
            a = read(
                r["ept_name"],
                bounds=(
                    float(pts["X"][i]) - 150,
                    float(pts["X"][i]) + 150,
                    float(pts["Y"][i]) - 150,
                    float(pts["Y"][i]) + 150,
                ),
                ground=not proxy,
            )
            if a is None:
                continue
            if proxy:
                a = a[a["Classification"] != 7]
            a = a[:: max(1, a.size // 1000)]
            lo, la = TO_LL.transform(a["X"], a["Y"])
            v, _ = ref_sample(np.asarray(lo), np.asarray(la))
            f = np.isfinite(v)
            if f.sum() > 20:
                Z.append(a["Z"][f].astype("f8"))
                R.append(v[f])
            if len(Z) >= 8:
                break
        Z, R = np.concatenate(Z), np.concatenate(R)
        out.update(
            R_med=round(float(np.median(R)), 2),
            Z_med=round(float(np.median(Z)), 2),
            dz_m=round(float(np.median(Z - R)), 3),
            nm_m=round(nm(Z - R), 3),
            dz_ft=round(float(np.median(Z * FT - R)), 3),
            nm_ft=round(nm(Z * FT - R), 3),
            ptp=round(float(np.ptp(R)), 1),
        )
    except Exception as e:
        out["err"] = type(e).__name__ + str(e)[:80]
    return out


if __name__ == "__main__":
    W = open(sys.argv[1]).read().split()
    out = sys.argv[2]
    seen = (
        {json.loads(line)["workunit"] for line in open(out)}
        if os.path.exists(out)
        else set()
    )
    with Pool(int(sys.argv[3])) as p, open(out, "a") as f:
        for r in p.imap_unordered(diag, [w for w in W if w not in seen]):
            f.write(json.dumps(r) + "\n")
            f.flush()
