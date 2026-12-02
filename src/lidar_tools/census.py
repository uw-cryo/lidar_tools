"""
Per-workunit census of the CRS that each 3DEP product form declares.

The census reads small remote files for every USGS WESM workunit: the WESM
row, the published point cloud index (or the first per-tile metadata XML when
no index exists), the EPT metadata and a sample of 1 m DEM tile labels. It
reports what each form declares and whether the declarations agree.

The census reads labels. Agreement between labels shows consistency and says
nothing about the coordinates themselves: see docs/3dep_datum_provenance.md,
sections 7 to 9.

Each row keeps the WESM fields and the index ETag it was built from, so a later
run reuses unchanged rows and re-reads only what USGS changed.
"""

from __future__ import annotations

import csv
import datetime
import hashlib
import io
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import median

import numpy as np
import requests

S3 = "https://prd-tnm.s3.amazonaws.com"
WESM_CSV_URL = f"{S3}/StagedProducts/Elevation/metadata/WESM.csv"
LPC_PREFIX = "StagedProducts/Elevation/LPC/Projects/"
ONEMETER_PREFIX = "StagedProducts/Elevation/1m/Projects/"
EPT_BASE = "https://s3-us-west-2.amazonaws.com/usgs-lidar-public"
TIMEOUT = 120

# A change in any of these fields, or in the index ETag, forces a re-read.
FINGERPRINT_FIELDS = (
    "horiz_crs",
    "vert_crs",
    "geoid",
    "lpc_pub_date",
    "lpc_update",
    "lpc_link",
)
WESM_COLUMNS = (
    "workunit",
    "project",
    "lpc_category",
    "onemeter_category",
    "spec",
    "ql",
    "collect_start",
    "collect_end",
) + FINGERPRINT_FIELDS
COLUMNS = WESM_COLUMNS + (
    "wesm_realization",
    "header_source",
    "header_status",
    "header_etag",
    "header_n_files",
    "header_n_crs",
    "header_n_empty",
    "header_realization",
    "header_realization_counts",
    "header_crs_name",
    "header_geogcs_name",
    "header_name_conflict",
    "header_vertical",
    "header_geoid",
    "lon",
    "lat",
    "position_source",
    "ept_name",
    "ept_join_tier",
    "ept_n_candidates",
    "ept_srs",
    "ept_software",
    "ept_points",
    "ept_etag",
    "onemeter_dir",
    "onemeter_join",
    "onemeter_n_sampled",
    "onemeter_realization",
    "onemeter_crs_name",
    "onemeter_datum_sentence",
    "shift_to_2011_m",
    "header_eq_wesm",
    "geoid_eq_wesm",
    "all_files_agree",
    "wesm_status",
)
EPT_COLUMNS = (
    "ept_name",
    "ept_srs",
    "ept_software",
    "ept_points",
    "ept_etag",
    "n_workunits_joined",
)
EPT_FIELDS = tuple(c for c in COLUMNS if c.startswith("ept_"))
ONEMETER_FIELDS = tuple(
    c for c in COLUMNS if c.startswith("onemeter_") and c != "onemeter_category"
)
NA = "na"


def classify_realization(crs_like) -> str:
    """
    Name the realization a CRS declares, in the groundcontrol vocabulary.

    Returns a NAD83 realization token, ``non-NAD83:<datum>`` for another
    datum, or ``unplaceable:<reason>`` when the input cannot be placed. The
    classifier raises on unplaceable input by design, so a census row records
    the reason instead of guessing.
    """
    import pyproj
    from groundcontrol.crs import nad83_realization

    if crs_like in (None, ""):
        return "unplaceable:empty"
    try:
        found = nad83_realization(crs_like)
    except Exception as exc:  # noqa: BLE001 - a row records any read failure
        return f"unplaceable:{type(exc).__name__}"
    if found is not None:
        return found.realization
    try:
        crs = pyproj.CRS.from_user_input(crs_like)
        member = crs.sub_crs_list[0] if crs.is_compound else crs
        datum = member.datum.name if member.datum is not None else "unknown"
    except Exception as exc:  # noqa: BLE001 - a row records any read failure
        return f"unplaceable:{type(exc).__name__}"
    if datum.lower() in ("unnamed", "unknown", ""):
        # Esri-style strings can leave the datum node blank and carry the
        # realization only in the CRS name (NAD_1983_2011_UTM_Zone_19N).
        named = _name_realization(crs.name)
        return "NAD83(1986)" if named == "bare" else (named or "unplaceable:no_datum")
    return f"non-NAD83:{datum.removesuffix(' ensemble')}"


def vertical_summary(crs_like) -> tuple[str, str]:
    """
    Return the vertical CRS name and the geoid token a CRS names.

    The vertical name is ``none`` for a CRS with no vertical member, which is
    a statement about the label only. The geoid token is the upper-cased
    ``GEOIDnn`` match, or an empty string.
    """
    import pyproj

    try:
        crs = pyproj.CRS.from_user_input(crs_like)
    except Exception:  # noqa: BLE001 - a row records any read failure
        return "unparsed", ""
    if not crs.is_compound:
        text = crs.to_wkt() if crs.is_vertical else ""
        return (crs.name if crs.is_vertical else "none"), _geoid_token(text)
    name = crs.sub_crs_list[1].name
    return name, _geoid_token(f"{crs.name} {name}")


def _geoid_token(text: str) -> str:
    match = re.search(
        r"geoid(?:[ _-]*model[ _-]*of)?[ _-]*(\d{2,4})[ _-]?([a-z])?(?![a-z0-9])",
        text or "",
        re.IGNORECASE,
    )
    if not match:
        return ""
    return f"GEOID{match.group(1)[-2:]}{(match.group(2) or '').upper()}"


def _name_realization(name: str) -> str:
    """Name the realization that a CRS name spells out; bare NAD83 is ``bare``."""
    text = (name or "").upper().replace("_", " ")
    for pattern, token in (
        (r"2011", "NAD83(2011)"),
        (r"HARN|HPGN", "NAD83(HARN)"),
        (r"NSRS\s*2007", "NAD83(NSRS2007)"),
        (r"CORS96", "NAD83(CORS96)"),
    ):
        if re.search(pattern, text):
            return token
    return "bare" if re.search(r"NAD\s*83|NAD 1983|NORTH AMERICAN", text) else ""


def wkt_names(wkt: str) -> tuple[str, str]:
    """Return the projected and geographic CRS names written in a WKT string."""
    projected = re.search(r'(?:PROJCS|PROJCRS)\["([^"]*)"', wkt or "")
    geographic = re.search(r'(?:GEOGCS|BASEGEOGCRS|GEOGCRS)\["([^"]*)"', wkt or "")
    return (
        projected.group(1) if projected else "",
        geographic.group(1) if geographic else "",
    )


def name_conflict(wkt: str) -> str:
    """
    Flag a WKT whose projected name spells a realization its base name lacks.

    A bare projected name above a specific base is ordinary and is not flagged.
    """
    projected, geographic = wkt_names(wkt)
    if not projected or not geographic:
        return NA
    named = _name_realization(projected)
    if named in ("", "bare"):
        return "false"
    return str(named != _name_realization(geographic)).lower()


def agreement(left: str, right: str) -> str:
    """Three-valued comparison: a missing or unplaceable side is ``na``."""
    for side in (left, right):
        if not side or side.startswith("unplaceable"):
            return NA
    return str(left == right).lower()


def geoid_flag(header_geoid: str, wesm_geoid: str) -> str:
    """Compare geoid tokens, treating an unnamed side as ``na``."""
    wesm = _geoid_token(wesm_geoid)
    if not header_geoid or not wesm:
        return NA
    return str(header_geoid == wesm).lower()


def lpc_tail(lpc_link: str) -> str | None:
    """Return the S3 key tail of a WESM ``lpc_link``, or None when blank."""
    marker = "Staged/Elevation/LPC/Projects/"
    if marker not in (lpc_link or ""):
        return None
    return lpc_link.split(marker, 1)[1].strip("/")


def summarize_vpc(document: dict) -> dict:
    """
    Reduce a published index to the distinct CRS strings and a median position.

    Returns ``{"n_files", "crs_counts", "x", "y"}``. A feature without
    ``proj:wkt2`` counts under the empty string, so a partly labeled index is
    visible rather than dropped. Some indexes hold ``bbox`` in the file's
    projected CRS rather than in degrees, so ``x`` and ``y`` are the median
    box center in whichever units the index used.
    """
    counts: dict[str, int] = {}
    xs, ys = [], []
    features = document.get("features", [])
    for feature in features:
        wkt = (feature.get("properties") or {}).get("proj:wkt2") or ""
        counts[wkt] = counts.get(wkt, 0) + 1
        bbox = feature.get("bbox") or []
        half = len(bbox) // 2
        if half in (2, 3):
            xs.append((bbox[0] + bbox[half]) / 2)
            ys.append((bbox[1] + bbox[half + 1]) / 2)
    return {
        "n_files": len(features),
        "crs_counts": counts,
        "x": median(xs) if xs else None,
        "y": median(ys) if ys else None,
    }


def plausible_position(lon, lat) -> bool:
    """
    Reject positions no 3DEP data can have.

    Some published indexes hold degrees computed without the UTM central
    meridian (lon 8.7 for a workunit near -97), and one EPT boundary sits at
    latitude 0. No 3DEP data lies between 60 W and 130 E or below 10 N.
    """
    return abs(lon) <= 180 and 10 <= lat <= 90 and not -60 < lon < 130


def position_lonlat(x, y, crs_text: str) -> tuple:
    """
    Return a longitude and latitude for an index position, or Nones.

    Values outside the geographic range are read as projected coordinates in
    the file CRS. The position only locates a shift grid lookup, so the
    transform ignores datum differences of a few meters.
    """
    import pyproj

    if x is None or y is None:
        return None, None
    if not (abs(x) <= 180 and abs(y) <= 90):
        try:
            crs = pyproj.CRS.from_user_input(crs_text)
            member = crs.sub_crs_list[0] if crs.is_compound else crs
            to_lonlat = pyproj.Transformer.from_crs(member, 4326, always_xy=True)
            x, y = to_lonlat.transform(x, y)
        except Exception:  # noqa: BLE001 - a row records any read failure
            return None, None
    return (x, y) if plausible_position(x, y) else (None, None)


class _Client:
    """Thread-shared HTTP session with S3 listing helpers."""

    def __init__(self, workers: int):
        self.session = requests.Session()
        adapter = requests.adapters.HTTPAdapter(
            pool_maxsize=workers + 4,
            max_retries=requests.adapters.Retry(
                total=4, backoff_factor=2, status_forcelist=(500, 502, 503, 504)
            ),
        )
        self.session.mount("https://", adapter)

    def list_keys(self, prefix: str, delimiter: str | None = "/") -> tuple[list, list]:
        """Return ``(keys, common_prefixes)`` for every page under ``prefix``."""
        keys, prefixes, token = [], [], None
        while True:
            params = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
            if delimiter:
                params["delimiter"] = delimiter
            if token:
                params["continuation-token"] = token
            reply = self.session.get(f"{S3}/", params=params, timeout=TIMEOUT)
            reply.raise_for_status()
            keys += re.findall(r"<Key>([^<]+)</Key>", reply.text)
            prefixes += re.findall(r"<Prefix>([^<]+)</Prefix>", reply.text)[1:]
            match = re.search(
                r"<NextContinuationToken>([^<]+)</NextContinuationToken>", reply.text
            )
            if not match:
                return keys, prefixes
            token = match.group(1)

    def head_etag(self, key: str) -> str:
        reply = self.session.head(f"{S3}/{key}", timeout=TIMEOUT)
        return reply.headers.get("ETag", "").strip('"') if reply.ok else ""


def _find_index(client: _Client, row: dict) -> tuple[str | None, str | None]:
    """Find a workunit's ``.vpc``: the documented name first, then any listed."""
    tail = lpc_tail(row["lpc_link"])
    if tail is None:
        return None, None
    expected = f"{LPC_PREFIX}{tail}/{row['workunit']}.vpc"
    if client.head_etag(expected):
        return expected, tail
    keys, _ = client.list_keys(f"{LPC_PREFIX}{tail}/")
    found = [k for k in keys if k.endswith(".vpc")]
    return (found[0] if found else None), tail


def _metadata_label(client: _Client, tail: str) -> tuple[str, str]:
    """
    Read the map projection name from a workunit's first per-tile XML.

    Returns ``(label, etag)``. Both are empty when no XML names a projection.
    This is USGS metadata, not a LAS header, and only workunits without an
    index use it.
    """
    keys, _ = client.list_keys(f"{LPC_PREFIX}{tail}/metadata/")
    xmls = [k for k in keys if k.lower().endswith(".xml")]
    if not xmls:
        return "", ""
    reply = client.session.get(f"{S3}/{xmls[0]}", timeout=TIMEOUT)
    if not reply.ok:
        return "", ""
    for tag in ("gridsysn", "mapprojn"):
        match = re.search(rf"<{tag}>([^<]+)</{tag}>", reply.text, re.IGNORECASE)
        if match and match.group(1).strip().upper() not in ("N/A", "NA", "UNKNOWN"):
            return match.group(1).strip(), reply.headers.get("ETag", "").strip('"')
    return "", reply.headers.get("ETag", "").strip('"')


def read_header(client: _Client, row: dict) -> dict:
    """Read one workunit's published CRS declaration, by index or by XML."""
    out = {
        "header_source": "none",
        "header_status": "no_lpc_link",
        "header_etag": "",
        "crs_counts": {},
        "n_files": 0,
        "lon": None,
        "lat": None,
    }
    key, tail = _find_index(client, row)
    if tail is None:
        return out
    if key is not None:
        reply = client.session.get(f"{S3}/{key}", timeout=TIMEOUT * 5)
        reply.raise_for_status()
        try:
            summary = summarize_vpc(json.loads(reply.content))
        except ValueError:
            # USGS has published truncated indexes. That is a finding about
            # the workunit, not a failed read.
            out.update(
                header_source="vpc",
                header_status="index_unparseable",
                header_etag=reply.headers.get("ETag", "").strip('"'),
            )
            return out
        counts = summary["crs_counts"]
        common = max(counts, key=lambda k: counts[k]) if counts else ""
        lon, lat = position_lonlat(summary["x"], summary["y"], common)
        out.update(
            header_source="vpc",
            header_status="ok" if summary["n_files"] else "empty_index",
            header_etag=reply.headers.get("ETag", "").strip('"'),
            crs_counts=counts,
            n_files=summary["n_files"],
            lon=lon,
            lat=lat,
        )
        return out
    label, etag = _metadata_label(client, tail)
    out.update(
        header_source="metadata_xml" if label else "none",
        header_status="ok" if label else "no_index_no_label",
        header_etag=etag,
        crs_counts={label: 1} if label else {},
        n_files=0,
    )
    return out


def read_onemeter_directories(client: _Client, samples: int = 3, select=None) -> dict:
    """
    Read the label of the first, middle and last tile in each 1 m directory.

    Returns ``{directory: {"n_sampled", "realizations", "crs_names",
    "sentence"}}``. A tile that cannot be opened counts as unplaceable.
    ``select`` takes the listed directory names and returns the ones to read.
    """
    import rasterio

    _, prefixes = client.list_keys(ONEMETER_PREFIX)
    names = [p[len(ONEMETER_PREFIX) :].strip("/") for p in prefixes]
    if select is not None:
        names = select(names)

    def read(name: str) -> tuple[str, dict]:
        keys, _ = client.list_keys(f"{ONEMETER_PREFIX}{name}/TIFF/", delimiter=None)
        tiles = [k for k in keys if k.lower().endswith(".tif")]
        picks = sorted({0, len(tiles) // 2, len(tiles) - 1}) if tiles else []
        realizations, crs_names, sentence = [], [], ""
        for index in picks[:samples]:
            try:
                with rasterio.open(f"/vsicurl/{S3}/{tiles[index]}") as src:
                    wkt = src.crs.to_wkt() if src.crs else ""
                realizations.append(classify_realization(wkt))
                crs_names.append(_crs_name(wkt))
            except Exception as exc:  # noqa: BLE001 - a row records any read failure
                realizations.append(f"unplaceable:{type(exc).__name__}")
        if tiles:
            meta = tiles[0].replace("/TIFF/", "/metadata/")[:-4] + "_meta.xml"
            reply = client.session.get(f"{S3}/{meta}", timeout=TIMEOUT)
            if reply.ok:
                match = re.search(
                    r"<horizdn>([^<]+)</horizdn>", reply.text, re.IGNORECASE
                )
                sentence = match.group(1).strip() if match else ""
        return name, {
            "n_sampled": len(picks),
            "realizations": sorted(set(realizations)),
            "crs_names": sorted(set(crs_names)),
            "sentence": sentence,
        }

    with ThreadPoolExecutor(8) as pool:
        return dict(pool.map(read, names))


def _crs_name(wkt: str) -> str:
    import pyproj

    try:
        return pyproj.CRS.from_user_input(wkt).name
    except Exception:  # noqa: BLE001 - a row records any read failure
        return ""


def join_onemeter(row: dict, directories: dict) -> tuple[str, str]:
    """
    Join a workunit to a 1 m directory and name how the join was made.

    A project-level or normalized join can land on a directory holding other
    workunits, so the join kind travels with the row.
    """
    from .catalog import normalize_ept_name

    if row["workunit"] in directories:
        return row["workunit"], "workunit"
    if row["project"] in directories:
        return row["project"], "project"
    target = normalize_ept_name(row["workunit"], 3)
    for name in directories:
        if normalize_ept_name(name, 3) == target:
            return name, "normalized"
    return "", "none"


def read_ept(client: _Client, resource: str) -> dict:
    """Read the SRS, point count, ETag and build software of one EPT resource."""
    out = {"srs": "", "software": "", "points": "", "etag": ""}
    reply = client.session.get(f"{EPT_BASE}/{resource}/ept.json", timeout=TIMEOUT)
    if not reply.ok:
        out["srs"] = f"http_{reply.status_code}"
        return out
    document = reply.json()
    srs = document.get("srs") or {}
    out["srs"] = f"{srs.get('authority', '')}:{srs.get('horizontal', '')}" + (
        f"+{srs['vertical']}" if srs.get("vertical") else ""
    )
    out["points"] = document.get("points", "")
    out["etag"] = reply.headers.get("ETag", "").strip('"')
    reply = client.session.get(f"{EPT_BASE}/{resource}/ept-build.json", timeout=TIMEOUT)
    if reply.ok:
        build = reply.json()
        out["software"] = (
            f"{build.get('software', '')} {build.get('version', '')}".strip()
        )
    return out


def shift_to_2011(lon, lat, realization: str) -> str:
    """Horizontal NADCON5 shift to NAD83(2011) at a position, in meters."""
    from groundcontrol.crs import NAD83_REALIZATIONS, realization_shift

    if lon is None or lat is None or realization == "NAD83(2011)":
        return ""
    if realization not in NAD83_REALIZATIONS:
        return ""
    try:
        bounds = (lon - 0.1, lat - 0.1, lon + 0.1, lat + 0.1)
        result = realization_shift([lon], [lat], realization, aoi_bounds_4326=bounds)
        return f"{float(np.hypot(result.dE[0], result.dN[0])):.3f}"
    except Exception as exc:  # noqa: BLE001 - a row records any read failure
        return f"failed:{type(exc).__name__}"


def _ept_columns(ept: dict) -> dict:
    return {
        "ept_name": ept.get("name", ""),
        "ept_join_tier": ept.get("tier", ""),
        "ept_n_candidates": ept.get("n_candidates", ""),
        "ept_srs": ept.get("srs", ""),
        "ept_software": ept.get("software", ""),
        "ept_points": ept.get("points", ""),
        "ept_etag": ept.get("etag", ""),
    }


def _onemeter_columns(onemeter: dict) -> dict:
    return {
        "onemeter_dir": onemeter.get("dir", ""),
        "onemeter_join": onemeter.get("join", "none"),
        "onemeter_n_sampled": onemeter.get("n_sampled", 0),
        "onemeter_realization": "|".join(onemeter.get("realizations", [])),
        "onemeter_crs_name": "|".join(onemeter.get("crs_names", [])),
        "onemeter_datum_sentence": onemeter.get("sentence", ""),
    }


def assemble_row(row: dict, header: dict, ept: dict, onemeter: dict) -> dict:
    """Build one census row from what was read; pure apart from classification."""
    out = {name: row.get(name, "") for name in WESM_COLUMNS}
    wesm_realization = classify_realization(row.get("horiz_crs", ""))
    counts: dict[str, int] = {}
    names = ["", ""]
    conflict, vertical, geoid = NA, "", ""
    first = True
    for crs_text, n in sorted(header["crs_counts"].items(), key=lambda kv: -kv[1]):
        if not crs_text:
            continue
        realization = classify_realization(crs_text)
        counts[realization] = counts.get(realization, 0) + n
        if first:
            first = False
            names = [_crs_name(crs_text), wkt_names(crs_text)[1]]
            conflict = name_conflict(crs_text)
            vertical, geoid = vertical_summary(crs_text)
    dominant = max(counts, key=lambda k: counts[k]) if counts else ""
    lon, lat, position_source = header["lon"], header["lat"], "index"
    if (
        lon is None
        and ept.get("lon") is not None
        and plausible_position(ept["lon"], ept["lat"])
    ):
        lon, lat, position_source = ept["lon"], ept["lat"], "ept_boundary"
    elif lon is None:
        position_source = ""
    readable = header["header_source"] == "vpc" and header["n_files"]
    out.update(
        wesm_realization=wesm_realization,
        header_source=header["header_source"],
        header_status=header["header_status"],
        header_etag=header["header_etag"],
        header_n_files=header["n_files"],
        header_n_crs=len([k for k in header["crs_counts"] if k]),
        header_n_empty=header["crs_counts"].get("", 0),
        header_realization=dominant,
        header_realization_counts=";".join(
            f"{name}={n}" for name, n in sorted(counts.items())
        ),
        header_crs_name=names[0],
        header_geogcs_name=names[1],
        header_name_conflict=conflict,
        header_vertical=vertical,
        header_geoid=geoid,
        lon="" if lon is None else f"{lon:.5f}",
        lat="" if lat is None else f"{lat:.5f}",
        position_source=position_source,
        shift_to_2011_m=shift_to_2011(lon, lat, dominant or wesm_realization),
        header_eq_wesm=agreement(dominant, wesm_realization),
        geoid_eq_wesm=geoid_flag(geoid, row.get("geoid", "")),
        all_files_agree=(str(len(counts) == 1).lower() if readable and counts else NA),
        wesm_status="current",
        **_ept_columns(ept),
        **_onemeter_columns(onemeter),
    )
    return out


def read_wesm(source: str = WESM_CSV_URL) -> tuple[list[dict], str]:
    """Return WESM rows and the SHA-256 of the exact bytes read."""
    if source.startswith("http"):
        reply = requests.get(source, timeout=TIMEOUT * 5)
        # An error page would otherwise parse as an empty or malformed census
        reply.raise_for_status()
        data = reply.content
    else:
        data = Path(source).read_bytes()
    text = data.decode("utf-8-sig")
    return list(csv.DictReader(io.StringIO(text))), hashlib.sha256(data).hexdigest()


def read_table(path: str | Path) -> tuple[dict, list[dict]]:
    """Read a census CSV. Returns its ``#`` header fields and its rows."""
    meta, lines = {}, []
    with open(path, newline="", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("# "):
                key, _, value = line[2:].partition("=")
                meta[key.strip()] = value.strip()
            else:
                lines.append(line)
    return meta, list(csv.DictReader(lines))


def _unchanged(old: dict, row: dict, etag: str) -> bool:
    if any(old.get(f, "") != row.get(f, "") for f in FINGERPRINT_FIELDS):
        return False
    return old.get("header_etag", "") == etag


def census(
    output: str | Path,
    wesm_source: str = WESM_CSV_URL,
    previous: str | Path | None = None,
    workunits: list[str] | None = None,
    workers: int = 8,
    partial: str | Path | None = None,
) -> dict:
    """
    Build the census table and return its counts.

    Parameters
    ----------
    output
        CSV path to write. Parent directories are created.
    wesm_source
        WESM CSV URL or local path.
    previous
        An earlier census CSV. Rows whose WESM fields and index ETag are
        unchanged are reused, and workunits gone from WESM are counted.
    workunits
        Restrict the run to these workunits, for a test.
    workers
        Concurrent workunit reads. Indexes are parsed in memory and never
        written to disk.
    partial
        JSONL path that holds finished rows, so an interrupted run resumes. It is
        removed, with the 1 m directory cache beside it, when a run completes
        with no read errors.
    """
    try:
        import groundcontrol  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "lidar-tools census needs groundcontrol for its CRS classifier. Run it "
            "in the dev environment (pixi run -e dev lidar-tools census ...). No "
            "other command needs groundcontrol."
        ) from exc
    rows, wesm_sha = read_wesm(wesm_source)
    n_wesm = len(rows)
    if workunits:
        rows = [r for r in rows if r["workunit"] in set(workunits)]
    client = _Client(workers)
    old = {}
    if previous and Path(previous).exists():
        old = {r["workunit"]: r for r in read_table(previous)[1]}
    partial_path = Path(partial or f"{output}.partial.jsonl")
    partial_path.parent.mkdir(parents=True, exist_ok=True)
    finished = {}
    if partial_path.exists():
        for line in partial_path.read_text().splitlines():
            record = json.loads(line)
            finished[record["workunit"]] = record

    from .catalog import load_ept_resources, resolve_ept_resource

    ept_index = load_ept_resources()
    centers = ept_index.geometry.representative_point()
    positions = {
        name: (point.x, point.y) for name, point in zip(ept_index["name"], centers)
    }
    names = list(ept_index["name"])
    select = None
    if workunits:
        # A restricted run reads only the resources and directories its rows join
        wanted = set()
        for row in rows:
            try:
                wanted.add(resolve_ept_resource(row["workunit"], ept_index)["ept_name"])
            except LookupError:
                pass
        names = [n for n in names if n in wanted]

        def select(listed: list[str]) -> list[str]:
            joined = {join_onemeter(r, dict.fromkeys(listed))[0] for r in rows}
            return sorted(joined - {""})

    with ThreadPoolExecutor(workers) as pool:
        ept_info = dict(zip(names, pool.map(lambda n: read_ept(client, n), names)))
    # The directory cache serves an interrupted full run only. It is removed
    # with the partial file when the census completes.
    onemeter_cache = partial_path.with_suffix(".onemeter.json")
    if onemeter_cache.exists() and not workunits:
        directories = json.loads(onemeter_cache.read_text())
    else:
        directories = read_onemeter_directories(client, select=select)
        if not workunits:
            onemeter_cache.write_text(json.dumps(directories))

    def fresh_ept(workunit: str) -> dict:
        try:
            resolved = resolve_ept_resource(workunit, ept_index)
        except LookupError:
            return {}
        name = resolved["ept_name"]
        lon, lat = positions[name]
        return {
            "name": name,
            "tier": resolved["tier"],
            "n_candidates": len(resolved["candidates"]),
            "lon": lon,
            "lat": lat,
            **ept_info[name],
        }

    def fresh_onemeter(row: dict) -> dict:
        directory, join = join_onemeter(row, directories)
        return dict(directories.get(directory, {}), dir=directory, join=join)

    def one(row: dict) -> dict:
        workunit = row["workunit"]
        ept, onemeter = fresh_ept(workunit), fresh_onemeter(row)
        previous_row = old.get(workunit)
        if previous_row:
            key, _ = _find_index(client, row)
            etag = client.head_etag(key) if key else previous_row.get("header_etag", "")
            if _unchanged(previous_row, row, etag):
                # The header is unchanged, but an EPT build or 1 m directory
                # can appear or be rebuilt independently of the index.
                return {
                    **previous_row,
                    **_ept_columns(ept),
                    **_onemeter_columns(onemeter),
                    "wesm_status": "current",
                }
        return assemble_row(row, read_header(client, row), ept, onemeter)

    todo = [r for r in rows if r["workunit"] not in finished]
    errors: dict[str, str] = {}
    with open(partial_path, "a") as sink, ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(one, r): r["workunit"] for r in todo}
        for done, future in enumerate(as_completed(futures), 1):
            workunit = futures[future]
            try:
                record = future.result()
            except Exception as exc:  # noqa: BLE001 - a row records any read failure
                errors[workunit] = f"{type(exc).__name__}: {exc}"[:200]
                print(f"ERROR {workunit}: {errors[workunit]}", flush=True)
                continue
            finished[workunit] = record
            sink.write(json.dumps(record) + "\n")
            sink.flush()
            if done % 50 == 0:
                print(f"{done}/{len(todo)} read, {len(errors)} errors", flush=True)

    current = {r["workunit"] for r in rows}
    removed = sorted(set(old) - current) if not workunits else []
    table = [finished[w] for w in current if w in finished]
    table += [{**old[w], "wesm_status": "removed"} for w in removed]
    table.sort(key=lambda r: r["workunit"])
    meta = census_metadata(wesm_sha, n_wesm, len(table), errors, removed)
    write_table(output, meta, table)
    joined: dict[str, int] = {}
    for record in table:
        if record.get("ept_name"):
            joined[record["ept_name"]] = joined.get(record["ept_name"], 0) + 1
    write_ept_table(Path(output).with_suffix(".ept.csv"), meta, ept_info, joined)
    if sum(r["wesm_status"] == "current" for r in table) + len(errors) != len(rows):
        raise RuntimeError("census row count does not match the WESM rows requested")
    if not errors:
        # The checkpoint and the directory cache resume an interrupted run. Kept
        # after a complete one, they would make the next census republish this one.
        partial_path.unlink(missing_ok=True)
        onemeter_cache.unlink(missing_ok=True)
    return {**meta, "errors": errors, "removed": removed}


def census_metadata(wesm_sha, n_wesm, n_rows, errors, removed) -> dict:
    """Header fields written at the top of the census CSV."""
    from importlib.metadata import PackageNotFoundError, version

    import groundcontrol
    import pyproj

    try:
        tool = version("lidar_tools")
    except PackageNotFoundError:
        tool = "source"
    return {
        "census_date": datetime.datetime.now(datetime.UTC).date().isoformat(),
        "lidar_tools": tool,
        "groundcontrol": groundcontrol.__version__,
        "proj": pyproj.proj_version_str,
        "wesm_sha256": wesm_sha,
        "wesm_rows": n_wesm,
        "census_rows": n_rows,
        "read_errors": len(errors),
        "removed_since_previous": len(removed),
    }


def write_table(path: str | Path, meta: dict, rows: list[dict]) -> None:
    """Write the CSV with its ``#`` metadata lines; columns are fixed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        handle.writelines(f"# {key}={value}\n" for key, value in meta.items())
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_ept_table(path, meta: dict, ept_info: dict, joined: dict) -> None:
    """Write one row per EPT resource, including those no workunit joins to."""
    with open(path, "w", newline="", encoding="utf-8") as handle:
        handle.writelines(f"# {key}={value}\n" for key, value in meta.items())
        writer = csv.DictWriter(handle, fieldnames=EPT_COLUMNS)
        writer.writeheader()
        for name in sorted(ept_info):
            info = ept_info[name]
            writer.writerow(
                {
                    "ept_name": name,
                    "ept_srs": info["srs"],
                    "ept_software": info["software"],
                    "ept_points": info["points"],
                    "ept_etag": info["etag"],
                    "n_workunits_joined": joined.get(name, 0),
                }
            )
