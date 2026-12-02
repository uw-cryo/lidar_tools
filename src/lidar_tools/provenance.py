"""
Measured vertical reference of each 3DEP EPT resource, read from a packaged table.

EPT declares no vertical CRS, and a few builds changed the heights: a source
vertical CRS that named a geoid grid had that geoid applied at build time, so
those heights are ellipsoidal under a NAVD88 label. Each row combines the EPT
build record with ground points compared against USGS DEMs, and is keyed to the
ETag of the ``ept.json`` it measured.

A row describes a resource, and ``dsm_functions.measure_3dep_vertical`` describes
the area of interest (AOI), so a run uses both and they must agree. The row
decides where the check cannot sample. The check decides where the row cannot
apply: a missing row, a changed ETag, or a mixed or unresolved verdict.

The table's method, counts and limits are in docs/3dep_datum_provenance.md,
section 9. scripts/build_3dep_table rebuilds it.
"""

from __future__ import annotations

from functools import lru_cache
from importlib.resources import as_file, files

import requests

from .census import EPT_BASE, read_table

TABLE_NAME = "3dep_ept_provenance.csv"
# Verdicts that say which source interpretation the final warp must use.
GEOID_REFERENCED = {
    "orthometric": True,
    "ellipsoidal": False,
    "ellipsoidal_source": False,
    "ellipsoidal_geoid_applied_at_build": False,
}
# Heights in feet labeled as meters: neither warp branch gives a correct height.
FEET_VERDICTS = ("feet_as_meters", "feet_as_meters_geoid_applied")
# A mixed row with this basis holds scaled and unscaled sources together, so a
# part of the resource is in feet labeled as meters.
MIXED_UNITS_BASIS = "sources_differ_units"


@lru_cache(maxsize=1)
def _load() -> tuple[dict, dict]:
    with as_file(files("lidar_tools").joinpath("data", TABLE_NAME)) as path:
        meta, rows = read_table(path)
    return meta, {row["ept_name"]: row for row in rows}


def table_metadata() -> dict:
    """Return the ``#`` metadata lines of the packaged table."""
    return dict(_load()[0])


def ept_row(ept_name: str) -> dict | None:
    """Return the table row for an EPT resource, or None if it has none."""
    row = _load()[1].get(ept_name)
    return dict(row) if row else None


def current_ept_etag(ept_name: str) -> str:
    """Return the live ETag of a resource's ``ept.json``, or "" if unreadable."""
    for _ in range(3):
        try:
            reply = requests.head(f"{EPT_BASE}/{ept_name}/ept.json", timeout=30)
        except requests.RequestException:
            continue
        if reply.ok:
            return reply.headers.get("ETag", "").strip('"')
    return ""


def ept_vertical_decision(ept_name: str, etag: str | None = None) -> dict:
    """
    Decide a resource's vertical reference from the table, if the table can.

    Parameters
    ----------
    ept_name
        The resolved EPT resource name.
    etag
        The resource's current ETag. Read from S3 when None.

    Returns
    -------
    dict
        A record for the processing metadata. ``source`` is "table" when the
        row applies and "live_check" otherwise, with the cause in ``reason``.
        ``geoid_referenced`` is True for geoid-referenced heights, False for ellipsoidal
        heights and None when the table cannot say. ``usable`` is False for
        heights in feet, in the whole resource or in a part of it, which no
        warp branch handles correctly. An unreadable
        ETag keeps that refusal, because the build has most likely not changed.
    """
    live = current_ept_etag(ept_name) if etag is None else etag
    row = ept_row(ept_name)
    record = {
        "source": "live_check",
        "reason": "",
        "geoid_referenced": None,
        "usable": True,
        "ept_name": ept_name,
        "ept_etag": live,
        "table_date": table_metadata().get("table_date", ""),
    }
    if row is None:
        return {**record, "reason": "no_table_row"}
    record.update(
        verdict=row["ept_vertical"],
        verdict_basis=row["ept_vertical_basis"],
        table_etag=row["ept_etag"],
    )
    if live and live != row["ept_etag"]:
        return {**record, "reason": "etag_changed"}
    if row["ept_vertical"] in FEET_VERDICTS or (
        row["ept_vertical"] == "mixed"
        and row["ept_vertical_basis"] == MIXED_UNITS_BASIS
    ):
        return {**record, "source": "table", "usable": False}
    if not live:
        return {**record, "reason": "etag_unreadable"}
    if row["ept_vertical"] not in GEOID_REFERENCED:
        return {**record, "reason": f"verdict_{row['ept_vertical']}"}
    return {
        **record,
        "source": "table",
        "geoid_referenced": GEOID_REFERENCED[row["ept_vertical"]],
    }


def resolve_ept_vertical(
    table: dict, measured: dict | None, inconclusive: str = ""
) -> dict:
    """
    Combine the table's decision with the check of the AOI into one answer.

    Parameters
    ----------
    table
        The record from ``ept_vertical_decision``.
    measured
        The record from ``measure_3dep_vertical``, or None if it was inconclusive.
    inconclusive
        The check's message when ``measured`` is None.

    Returns
    -------
    dict
        The combined record, with ``geoid_referenced`` and ``decided_by``.

    Raises
    ------
    ValueError
        If the table and the check disagree, or neither can decide. A guess
        here is a height error the size of the geoid.
    """
    record = {**table, **(measured or {})}
    if inconclusive:
        record["check_inconclusive"] = inconclusive
    from_table = table["source"] == "table"
    if measured is None or not measured["separable"]:
        if from_table:
            return {
                **record,
                "geoid_referenced": table["geoid_referenced"],
                "decided_by": "table",
            }
        raise ValueError(
            inconclusive
            or "Vertical datum check failed: the local geoid is too small to separate "
            "geoid-referenced from ellipsoidal heights, and the provenance table has "
            f"no usable row ({table['reason']}). Set ept_vertical if the source "
            "vertical datum is known."
        )
    if from_table and measured["geoid_referenced"] != table["geoid_referenced"]:
        raise ValueError(
            f"Vertical datum check failed: the provenance table says {table['verdict']} "
            f"for {table['ept_name']}, but this AOI measures "
            f"{measured['median_diff_m']:+.2f} m against {measured['reference']} with "
            f"a local geoid of {measured['expected_undulation_m']:+.2f} m. The build "
            "may treat this area differently from the rest of the resource. Inspect "
            "the products and set ept_vertical to the value this AOI needs."
        )
    return {**record, "decided_by": "table+check" if from_table else "check"}
