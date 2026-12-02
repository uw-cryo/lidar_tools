"""Join census, build record, 1/3 DEM probe and tile probe into the provenance table.

Run from the directory holding the inputs. Usage: build_table.py OUTPUT_CSV"""

import datetime
import json
import math
import os
import sys
import pandas as pd
import pyproj
from lidar_tools.census import classify_realization, read_table


def L(f):
    o = {}
    for line in open(f):
        r = json.loads(line)
        o[r["workunit"]] = r
    return o


d = pd.read_csv(
    "3dep_crs_census.csv", comment="#", keep_default_na=False, low_memory=False
)
B, P, A, X, S = (
    L("build.jsonl"),
    L("probe13.jsonl"),
    L("probe_all.jsonl"),
    L("pass3.jsonl"),
    L("scan_sources.jsonl"),
)
op = pyproj.transformer.TransformerGroup(
    4152, 4326, always_xy=True, allow_ballpark=True
).transformers[1]
assert "WGS 84 (3)" in op.description
# Feet verdicts come only from this pass, so an empty one changes them silently
assert X, "pass3.jsonl is empty"


def enu(lon, lat):
    x, y = op.transform(lon, lat)[:2]
    return (x - lon) * 111319.49 * math.cos(math.radians(lat)), (y - lat) * 110950


ELL = ("ellipsoid", "wgs 84 ell")
rows = []
for _, c in d[d.ept_name != ""].iterrows():
    w = c.workunit
    b = B.get(w, {})
    p = P.get(w, {})
    a = A.get(w, {})
    x = X.get(w, {})
    vc = b.get("vcrs") or {}
    vn = max(vc, key=vc.get) if vc else ""
    hc = b.get("hcrs") or {}
    hn = max(hc, key=hc.get) if hc else ""
    g = [k for k in (b.get("grids") or {}) if k]
    bdz = (b.get("dzmin") or [None])[0]
    fac = (b.get("factor") or [None])[0]
    N = p.get("n_geoid")
    dz = p.get("dz13")
    nm = p.get("nmad13")
    dt = a.get("dz_tile")
    ref_dz = dt if dt is not None else dz
    label_ell = any(q in vn.lower() for q in ELL)
    applied = bdz is not None and abs(bdz) > 0.05 and abs(bdz) < 200
    # measured class
    m = "unmeasured"
    if dz is not None:
        ft = (
            x.get("dz_ft") is not None
            and x["nm_ft"] < 0.5 * x["nm_m"]
            and N not in (None, 0)
        )
        if ft and abs(x["dz_ft"] - 0.3048 * N) < 1:
            m = "feet_with_geoid"
        elif ft and abs(x["dz_ft"]) < 1:
            m = "feet"
        elif N in (None, 0):
            m = "orthometric" if abs(dz) < 3 else "other"
        elif abs(dz) < 3 and abs(dz - N) >= 3:
            m = "orthometric"
        elif abs(dz) >= 3 and abs(dz - N) < 3:
            m = "ellipsoidal"
        elif abs(dz) < 3 and abs(dz - N) < 3:
            m = (
                "orthometric"
                if abs(dz) < abs(dz - N) - 3 * (nm or 0)
                else (
                    "ellipsoidal"
                    if abs(dz - N) < abs(dz) - 3 * (nm or 0)
                    else "not_separable"
                )
            )
        else:
            m = "other"
    # record class
    if not b.get("used"):
        r = "no_record"
    elif label_ell:
        r = "ellipsoidal_source"
    elif applied:
        r = "geoid_applied"
    else:
        r = "no_vertical_change"
    # verdict
    if r == "no_vertical_change" and m == "orthometric":
        v, conf = "orthometric", "record+measured"
    elif r == "geoid_applied" and m == "ellipsoidal":
        v, conf = "ellipsoidal_geoid_applied_at_build", "record+measured"
    elif r == "geoid_applied" and m in ("feet_with_geoid",):
        v, conf = "feet_as_meters_geoid_applied", "record+measured"
    elif (
        r == "geoid_applied"
        and x.get("dz_ft") is not None
        and x["nm_ft"] < 0.5 * x["nm_m"]
    ):
        v, conf = "feet_as_meters_geoid_applied", "record+measured_low_precision"
    elif r == "ellipsoidal_source" and m in ("ellipsoidal", "not_separable"):
        v, conf = "ellipsoidal_source", "record+measured"
    elif r == "no_vertical_change" and m == "feet" and (x.get("R_med") or 0) > 5:
        v, conf = "feet_as_meters", "record+measured"
    elif r == "no_vertical_change" and m == "not_separable":
        v, conf = "orthometric", "record_only"
    elif r == "no_record" and m == "orthometric":
        v, conf = "orthometric", "measured_only"
    elif r == "no_record" and m == "ellipsoidal":
        v, conf = "ellipsoidal", "measured_only"
    elif r == "geoid_applied" and m == "orthometric":
        v, conf = "orthometric", "measured_only;build_bounds_disagree"
    else:
        v, conf = "unresolved", f"record={r};measured={m}"
    # A resource-level verdict needs every source to agree. The scan reads them
    # all, and the windows catch an area the pooled median hides.
    s = S[w]
    assert s["status"] == "ok", w
    pairs = [
        (q, g)
        for q, g in zip(p.get("win_med") or [], p.get("win_geoid") or [])
        if q is not None and g is not None
    ]
    wins = [(q, g) for q, g in pairs if abs(g) >= 6]
    if s["n_z_other"] and s["n_z_kept"]:
        # Scaled and unscaled sources: one part holds feet labeled as meters,
        # and the check of an AOI cannot be relied on to find it, so a run
        # refuses this basis
        v, conf = "mixed", "sources_differ_units"
    elif (s["n_grid"] and s["n_no_grid"]) or (s["n_z_moved"] and s["n_z_kept"]):
        v, conf = "mixed", "sources_differ"
    elif any(abs(q) < 3 for q, _ in wins) and any(abs(q - g) < 3 for q, g in wins):
        v, conf = "mixed", "windows_differ"
    elif (
        v not in ("unresolved",)
        and not v.startswith("feet")
        and any(abs(q) > 50 and abs(q - g) > 50 for q, g in pairs)
    ):
        # No surface change explains this, and an unseen part in feet would.
        # Feet rows are far from both by construction.
        v, conf = "unresolved", "window_far_from_both"
    elif v != "unresolved" and ((x["nm_ft"] if v.startswith("feet") else nm) or 0) > 2:
        # Feet rows scatter in the meter comparison by construction
        v, conf = "unresolved", f"spread_{conf}"
    # horizontal, EPT against tile
    fx, fy = a.get("fit_x"), a.get("fit_y")
    tile = "no_tile_compared"
    if fx is not None:
        mag = math.hypot(fx, fy)
        usable = (
            a["nmad"] < 0.6
            and a["slope_med"] > 0.03
            and (abs(a["dz_tile"]) < 3 or v.startswith("ellipsoidal"))
        )
        if not usable:
            tile = "not_resolved_flat_or_noisy"
        else:
            o = (
                enu(float(a["lon"]), float(a["lat"]))
                if a.get("lon") not in ("", None)
                else (9, 9)
            )
            if (
                "HARN" in c.header_realization
                and math.hypot(fx - o[0], fy - o[1]) < 0.2
                and mag > 0.5
            ):
                tile = "offset_matches_harn_to_wgs84_helmert"
            elif mag <= 0.25:
                tile = "agrees_within_0.25m"
            elif mag <= 0.5 and abs(abs(fx) - abs(fy)) < 0.08:
                tile = "diagonal_0.25_0.5m"
            else:
                tile = "offset_unexplained"
    dx, dy = (b.get("dx") or [None])[0], (b.get("dy") or [None])[0]
    tie = (
        "null_tie"
        if dx is not None and max(abs(dx), abs(dy)) < 0.01
        else ("offset_from_null" if dx is not None else "no_record")
    )
    real = c.header_realization or c.wesm_realization
    basis = "header" if c.header_realization else "wesm"
    if real.startswith(("unplaceable", "non-NAD83")) or real == "":
        if hn:
            real = "NAD83(HARN)" if "HARN" in hn else classify_realization(hn)
        basis = "build_record"
    rows.append(
        dict(
            workunit=w,
            project=c.project,
            lpc_category=c.lpc_category,
            ept_name=c.ept_name,
            ept_etag=c.ept_etag,
            ept_software=c.ept_software,
            n_sources=b.get("n_sources"),
            n_sources_read=b.get("used"),
            n_sources_scanned=s["n_read"],
            n_sources_with_grid=s["n_grid"],
            n_sources_z_moved=s["n_z_moved"],
            source_horizontal_crs=hn,
            source_vertical_crs=vn,
            source_grid=",".join(g),
            wesm_realization=c.wesm_realization,
            header_realization=c.header_realization,
            best_realization=real,
            realization_basis=basis,
            laz_vertical="ellipsoidal"
            if label_ell
            else (
                "NAVD88_feet_labeled_meters"
                if v.startswith("feet")
                else ("declared:" + vn if vn else "not_read")
            ),
            ept_vertical=v,
            ept_vertical_basis=conf,
            ept_tie=tie,
            build_dz_m=bdz,
            build_z_factor=fac,
            dz_13_m=dz,
            nmad_13_m=nm,
            dz_tile_m=dt,
            geoid_height_m=N,
            tile_vs_ept=tile,
            tile_fit_e_m=fx,
            tile_fit_n_m=fy,
            tile_fit_se_e_m=a.get("se_x"),
            tile_fit_se_n_m=a.get("se_y"),
            tile=a.get("tile", ""),
            onemeter_dir=c.onemeter_dir,
            collect_start=c.collect_start,
            collect_end=c.collect_end,
            epoch_by_policy="2010.0 realization epoch for NAD83(2011); none declared otherwise",
        )
    )
T = pd.DataFrame(rows)
meta = read_table("3dep_crs_census.csv")[0]
header = {
    "table_date": datetime.date.fromtimestamp(
        os.path.getmtime("scan_sources.jsonl")
    ).isoformat(),
    "census_date": meta["census_date"],
    "groundcontrol": meta["groundcontrol"],
    "proj": meta["proj"],
    "wesm_sha256": meta["wesm_sha256"],
    "rows": len(T),
    "method": "docs/3dep_datum_provenance.md section 9",
}
with open(sys.argv[1], "w", newline="", encoding="utf-8") as out:
    out.writelines(f"# {k}={v}\n" for k, v in header.items())
    T.to_csv(out, index=False)
print(len(T))
print(T.ept_vertical.value_counts().to_string())
print(T.ept_vertical_basis.value_counts().to_string())
print(T.ept_tie.value_counts().to_dict())
print(T.tile_vs_ept.value_counts().to_string())
print(pd.crosstab(T.lpc_category, T.ept_vertical).to_string())
print(
    "non-orth rows, Meets:",
    T[(T.ept_vertical != "orthometric") & T.lpc_category.str.startswith("Meets")][
        ["workunit", "ept_vertical", "ept_vertical_basis", "dz_13_m"]
    ].to_string(),
)
print(
    T[T.ept_vertical == "unresolved"][
        [
            "workunit",
            "ept_vertical_basis",
            "dz_13_m",
            "nmad_13_m",
            "geoid_height_m",
            "build_dz_m",
            "source_vertical_crs",
        ]
    ].to_string()
)
print(
    T[T.ept_tie == "offset_from_null"][
        ["workunit", "build_dz_m", "source_horizontal_crs"]
    ].to_string()
)
print(
    T[T.tile_vs_ept == "offset_unexplained"][
        [
            "workunit",
            "best_realization",
            "tile_fit_e_m",
            "tile_fit_n_m",
            "tile_fit_se_e_m",
            "tile_fit_se_n_m",
            "tile",
        ]
    ].to_string()
)
