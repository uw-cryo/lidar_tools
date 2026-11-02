"""Read every source record of every EPT resource and count its build states.

A build can treat sources differently, so a sample cannot rule out a mixed resource. Metadata only, resumable, one row per resource.
Usage: scan_sources.py OUT WORKERS [workunit ...]"""

import json
import os
import re
import sys
from multiprocessing import Pool

import pandas as pd
import requests

EPT = "https://s3-us-west-2.amazonaws.com/usgs-lidar-public"
GRID = re.compile(r'PROJ4_GRIDS\\?"\s*,\s*\\?"([^"\\]+)')
SESSION = requests.Session()
SESSION.mount("https://", requests.adapters.HTTPAdapter(max_retries=5))


def get(url):
    for _ in range(4):
        try:
            reply = SESSION.get(url, timeout=120)
        except requests.RequestException:
            continue
        if reply.ok:
            return reply.json()
        if reply.status_code == 404:
            return None
    raise RuntimeError(f"unreadable: {url}")


def records(name):
    """Yield every source record from either layout; the list layout batches them."""
    listing = get(f"{EPT}/{name}/ept-sources/list.json")
    if isinstance(listing, list) and get(f"{EPT}/{name}/ept-sources/0.json"):
        for start in range(0, len(listing), 100):
            chunk = get(f"{EPT}/{name}/ept-sources/{start}.json") or {}
            yield from chunk.values()
        return
    token = None
    while True:
        params = {
            "list-type": "2",
            "prefix": f"{name}/ept-sources/",
            "max-keys": "1000",
        }
        if token:
            params["continuation-token"] = token
        text = SESSION.get(EPT + "/", params=params, timeout=120).text
        for key in re.findall(r"<Key>([^<]+\.json)</Key>", text):
            if not key.endswith("/list.json"):
                record = get(f"{EPT}/{key}")
                if isinstance(record, dict):
                    yield record
        found = re.search(r"<NextContinuationToken>([^<]+)<", text)
        if not found:
            return
        token = found.group(1)


def scan(row):
    name = row["ept_name"]
    out = {
        "workunit": row["workunit"],
        "ept_name": name,
        "n_read": 0,
        "n_grid": 0,
        "n_no_grid": 0,
        "n_z_moved": 0,
        "n_z_kept": 0,
        "n_no_z": 0,
        "grids": {},
    }
    try:
        for source in records(name):
            out["n_read"] += 1
            metadata = source.get("metadata") or {}
            metadata = metadata.get("readers.las", metadata)
            wkt = (
                metadata.get("comp_spatialreference")
                or metadata.get("spatialreference")
                or ""
            )
            found = GRID.search(wkt)
            out["n_grid" if found else "n_no_grid"] += 1
            if found:
                out["grids"][found.group(1)] = out["grids"].get(found.group(1), 0) + 1
            bounds, minz, maxz = (
                source.get("bounds"),
                metadata.get("minz"),
                metadata.get("maxz"),
            )
            if not bounds or minz is None or maxz is None:
                out["n_no_z"] += 1
            elif (
                abs(bounds[2] - minz) > 0.05
                and maxz - minz > 0
                and abs((bounds[5] - bounds[2]) / (maxz - minz) - 1) < 0.01
            ):
                # Moved without a scale: a unit conversion is not a datum shift
                out["n_z_moved"] += 1
            else:
                out["n_z_kept"] += 1
        out["status"] = "ok"
    except Exception as exc:  # noqa: BLE001 - a row records any read failure
        out["status"] = f"{type(exc).__name__}: {exc}"[:200]
    return out


if __name__ == "__main__":
    output, workers = sys.argv[1], int(sys.argv[2])
    table = pd.read_csv(
        "3dep_crs_census.csv", comment="#", keep_default_na=False, low_memory=False
    )
    table = table[table.ept_name != ""]
    if sys.argv[3:]:
        table = table[table.workunit.isin(sys.argv[3:])]
    seen = set()
    if os.path.exists(output):
        seen = {
            json.loads(line)["workunit"]
            for line in open(output)
            if '"status": "ok"' in line
        }
    todo = [dict(r) for _, r in table.iterrows() if r["workunit"] not in seen]
    print("todo", len(todo), flush=True)
    with Pool(workers) as pool, open(output, "a") as handle:
        for done, result in enumerate(pool.imap_unordered(scan, todo), 1):
            handle.write(json.dumps(result) + "\n")
            handle.flush()
            print(
                done,
                result["workunit"],
                result["n_read"],
                result["status"][:40],
                flush=True,
            )
