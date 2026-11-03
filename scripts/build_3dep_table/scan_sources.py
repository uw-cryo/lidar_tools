"""Read every source record of every EPT resource and count its build states.

A build can treat sources differently, so a sample cannot rule out a mixed resource. Metadata only, resumable, one row per resource.
Usage: scan_sources.py OUT WORKERS [workunit ...]"""

import json
import os
import re
import sys
import time
from multiprocessing import Pool

import pandas as pd
import requests

EPT = "https://s3-us-west-2.amazonaws.com/usgs-lidar-public"
GRID = re.compile(r'PROJ4_GRIDS\\?"\s*,\s*\\?"([^"\\]+)')
SESSION = requests.Session()
SESSION.mount("https://", requests.adapters.HTTPAdapter(max_retries=5))


def fetch(url, **params):
    """One reply, waiting out an outage, or RuntimeError once it lasts too long."""
    for attempt in range(9):
        try:
            reply = SESSION.get(url, params=params, timeout=120)
        except requests.RequestException:
            reply = None
        if reply is not None and (reply.ok or reply.status_code == 404):
            return reply
        time.sleep(min(2**attempt, 120))
    raise RuntimeError(f"unreadable: {url}")


def get(url):
    reply = fetch(url)
    return reply.json() if reply.ok else None


def stem(path):
    return os.path.splitext(os.path.basename(path))[0]


def current_sources(name, listing):
    """Stems of the sources in this build, or None if list.json cannot say.

    A rebuild can leave records of an earlier build behind, and those describe
    nothing in the tree. list.json decides only where its points add up to the
    resource's."""
    if not isinstance(listing, list):
        return None
    total = get(f"{EPT}/{name}/ept.json")["points"]
    if abs(sum(s.get("points") or 0 for s in listing) - total) > 0.01 * total:
        return None
    return {stem(s["id"]) for s in listing}


def keys(name):
    """Every record key of a resource, batched chunks included."""
    token = None
    while True:
        params = {
            "list-type": "2",
            "prefix": f"{name}/ept-sources/",
            "max-keys": "1000",
        }
        if token:
            params["continuation-token"] = token
        reply = fetch(EPT + "/", **params)
        # A failed page would otherwise end the listing and pass as complete
        reply.raise_for_status()
        text = reply.text
        yield from re.findall(r"<Key>([^<]+\.json)</Key>", text)
        found = re.search(r"<NextContinuationToken>([^<]+)<", text)
        if not found:
            return
        token = found.group(1)


def records(name):
    """Yield every current source record from either layout."""
    listing = get(f"{EPT}/{name}/ept-sources/list.json")
    keep = current_sources(name, listing)
    first = get(f"{EPT}/{name}/ept-sources/0.json")
    if isinstance(listing, list) and first:
        if "bounds" in first:
            # A few builds number one record per file instead of batching by 100
            for index in range(len(listing)):
                yield get(f"{EPT}/{name}/ept-sources/{index}.json")
            return
        # A stale chunk can outrank the list, so the list length cannot bound them
        for key in keys(name):
            if stem(key).isdigit():
                chunk = get(f"{EPT}/{key}") or {}
                for source, record in chunk.items():
                    if keep is None or stem(source) in keep:
                        yield record
        return
    for key in keys(name):
        if key.endswith(("/list.json", "/manifest.json")):
            continue
        if keep is None or stem(key) in keep:
            record = get(f"{EPT}/{key}")
            if isinstance(record, dict):
                yield record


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
        "n_z_other": 0,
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
            elif abs(bounds[2] - minz) <= 0.05 and abs(bounds[5] - maxz) <= 0.05:
                out["n_z_kept"] += 1
            elif (
                abs(bounds[2] - minz) > 0.05
                and maxz - minz > 0
                and abs((bounds[5] - bounds[2]) / (maxz - minz) - 1) < 0.01
            ):
                # Moved without a scale: a unit conversion is not a datum shift
                out["n_z_moved"] += 1
            else:
                out["n_z_other"] += 1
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
    # Named workunits are always read again
    if os.path.exists(output) and not sys.argv[3:]:
        seen = {
            json.loads(line)["workunit"]
            for line in open(output)
            if '"status": "ok"' in line
        }
    todo = [dict(r) for _, r in table.iterrows() if r["workunit"] not in seen]
    print("todo", len(todo), flush=True)
    failed = 0
    with Pool(workers) as pool, open(output, "a") as handle:
        for done, result in enumerate(pool.imap_unordered(scan, todo), 1):
            handle.write(json.dumps(result) + "\n")
            handle.flush()
            failed += result["status"] != "ok"
            print(
                done,
                result["workunit"],
                result["n_read"],
                result["status"][:40],
                flush=True,
            )
    # Failed rows are recorded, and a clean exit must not hide them
    sys.exit(1 if failed else 0)
