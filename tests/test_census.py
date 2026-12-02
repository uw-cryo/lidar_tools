"""Offline tests for the 3DEP CRS census: no network, no real inventory."""

import pytest

from lidar_tools import census as c


def _row(**over):
    row = dict.fromkeys(c.WESM_COLUMNS, "")
    row.update(workunit="W", project="P", horiz_crs="6340", geoid="GEOID18")
    row.update(over)
    return row


def _header(crs_counts, source="vpc", n_files=None):
    return {
        "header_source": source,
        "header_status": "ok",
        "header_etag": "e",
        "crs_counts": crs_counts,
        "n_files": sum(crs_counts.values()) if n_files is None else n_files,
        "lon": -115.0,
        "lat": 36.0,
    }


def test_summarize_keeps_every_crs_and_unlabeled_files():
    doc = {
        "features": [
            {"properties": {"proj:wkt2": "A"}, "bbox": [0, 0, 1, 2, 2, 3]},
            {"properties": {"proj:wkt2": "B"}, "bbox": [2, 2, 1, 4, 4, 3]},
            {"properties": {}, "bbox": [4, 4, 6, 6]},
        ]
    }
    out = c.summarize_vpc(doc)
    assert out["crs_counts"] == {"A": 1, "B": 1, "": 1}
    assert out["n_files"] == 3
    assert (out["x"], out["y"]) == (3, 3)


def test_summarize_empty_index_has_no_position():
    out = c.summarize_vpc({"features": []})
    assert out["n_files"] == 0
    assert out["x"] is None


def test_position_passes_degrees_and_converts_projected():
    pyproj = pytest.importorskip("pyproj")
    assert c.position_lonlat(-77.0, 37.0, "") == (-77.0, 37.0)
    x, y = pyproj.Transformer.from_crs(4326, 26918, always_xy=True).transform(
        -75.0, 37.0
    )
    lon, lat = c.position_lonlat(x, y, "EPSG:26918")
    assert lon == pytest.approx(-75.0, abs=1e-6)
    assert lat == pytest.approx(37.0, abs=1e-6)


def test_position_unreadable_crs_is_missing_not_wrong():
    assert c.position_lonlat(500000.0, 4100000.0, "not a crs") == (None, None)


@pytest.mark.parametrize(
    "left,right,expected",
    [
        ("NAD83(2011)", "NAD83(2011)", "true"),
        ("NAD83(HARN)", "NAD83(2011)", "false"),
        ("", "NAD83(2011)", "na"),
        ("NAD83(2011)", "", "na"),
        ("unplaceable:ValueError", "unplaceable:ValueError", "na"),
    ],
)
def test_agreement_never_passes_on_missing_input(left, right, expected):
    assert c.agreement(left, right) == expected


@pytest.mark.parametrize(
    "header,wesm,expected",
    [
        ("GEOID18", "GEOID18", "true"),
        ("GEOID12B", "Geoid12b", "true"),
        ("GEOID12A", "GEOID12B", "false"),
        ("", "GEOID18", "na"),
        ("GEOID18", "Unknown", "na"),
    ],
)
def test_geoid_flag(header, wesm, expected):
    assert c.geoid_flag(header, wesm) == expected


def test_lpc_tail():
    link = "https://rockyweb.usgs.gov/vdelivery/Datasets/Staged/Elevation/LPC/Projects/a/b/"
    assert c.lpc_tail(link) == "a/b"
    assert c.lpc_tail("") is None


def test_unchanged_requires_same_fields_and_etag():
    row = _row()
    old = dict(row, header_etag="e")
    assert c._unchanged(old, row, "e")
    assert not c._unchanged(old, row, "new")
    assert not c._unchanged(old, _row(lpc_update="2026-01-01"), "e")


def test_assemble_flags_disagreement_and_mixed_files():
    pytest.importorskip("groundcontrol")
    row = _row(horiz_crs="6340")
    out = c.assemble_row(row, _header({"EPSG:3744": 3, "EPSG:6340": 1}), {}, {})
    assert out["header_realization"] == "NAD83(HARN)"
    assert out["header_realization_counts"] == "NAD83(2011)=1;NAD83(HARN)=3"
    assert out["header_eq_wesm"] == "false"
    assert out["all_files_agree"] == "false"


def test_assemble_without_header_is_na_not_pass():
    pytest.importorskip("groundcontrol")
    header = _header({}, source="none")
    header.update(lon=None, lat=None, header_status="no_index_no_label")
    out = c.assemble_row(_row(), header, {}, {})
    assert out["header_eq_wesm"] == "na"
    assert out["all_files_agree"] == "na"
    assert out["geoid_eq_wesm"] == "na"


def test_metadata_source_cannot_claim_all_files_agree():
    pytest.importorskip("groundcontrol")
    header = _header({"NAD83 / UTM zone 19N": 1}, source="metadata_xml", n_files=0)
    out = c.assemble_row(_row(horiz_crs="26919"), header, {}, {})
    assert out["header_source"] == "metadata_xml"
    assert out["all_files_agree"] == "na"


def test_table_round_trip(tmp_path):
    path = tmp_path / "t.csv"
    row = dict.fromkeys(c.COLUMNS, "")
    row["workunit"] = "W"
    c.write_table(path, {"census_date": "2026-10-30"}, [row])
    meta, rows = c.read_table(path)
    assert meta["census_date"] == "2026-10-30"
    assert rows[0]["workunit"] == "W"


@pytest.mark.parametrize(
    "text,token",
    [
        ("NAVD88 height - Geoid12B (metre)", "GEOID12B"),
        ("NAVD88 - GEOID 18 (ftUS)", "GEOID18"),
        ("US Geoid Model of 2018", "GEOID18"),
        ("US Geoid Model of 2012 B", "GEOID12B"),
        ("NAVD88 height", ""),
        ("Geoid_12A", "GEOID12A"),
    ],
)
def test_geoid_token_forms(text, token):
    assert c._geoid_token(text) == token


def test_name_conflict_flags_self_contradicting_header():
    both = 'PROJCS["NAD83(HARN) / Florida",GEOGCS["NAD83",DATUM["x"]]]'
    assert c.name_conflict(both) == "true"
    bare_over_specific = 'PROJCS["NAD83 / UTM",GEOGCS["NAD83(2011)",DATUM["x"]]]'
    assert c.name_conflict(bare_over_specific) == "false"
    assert c.name_conflict('GEOGCS["NAD83",DATUM["x"]]') == "na"


def test_string_variants_of_one_realization_do_not_fail_all_files_agree():
    pytest.importorskip("groundcontrol")
    header = _header({"EPSG:6340": 3, "EPSG:6341": 2, "": 1}, n_files=6)
    out = c.assemble_row(_row(), header, {}, {})
    assert out["all_files_agree"] == "true"
    assert out["header_n_crs"] == 2
    assert out["header_n_empty"] == 1


def test_blank_datum_uses_the_crs_name():
    pytest.importorskip("groundcontrol")
    assert c._name_realization("NAD_1983_2011_UTM_Zone_19N") == "NAD83(2011)"
    assert c._name_realization("NAD_1983_CORS96_UTM_Zone_10N") == "NAD83(CORS96)"
    assert c._name_realization("NAD_1983_UTM_Zone_10N") == "bare"
    assert c._name_realization("WGS 84 / UTM zone 10N") == ""


def test_assemble_keeps_an_unparseable_index_as_na():
    pytest.importorskip("groundcontrol")
    header = _header({}, n_files=0)
    header.update(lon=None, lat=None, header_status="index_unparseable")
    out = c.assemble_row(_row(), header, {}, {})
    assert out["header_status"] == "index_unparseable"
    assert out["header_eq_wesm"] == "na"
    assert out["all_files_agree"] == "na"


def test_position_rejects_degrees_outside_us_longitudes():
    assert c.position_lonlat(8.69, 48.27, "") == (None, None)
    assert c.position_lonlat(144.8, 13.4, "") == (144.8, 13.4)
    assert c.position_lonlat(-156.9, 21.1, "") == (-156.9, 21.1)


def test_read_wesm_raises_on_an_http_error(monkeypatch):
    class Reply:
        content = b"<Error><Code>AccessDenied</Code></Error>"

        def raise_for_status(self):
            raise c.requests.HTTPError("403")

    monkeypatch.setattr(c.requests, "get", lambda *a, **k: Reply())
    with pytest.raises(c.requests.HTTPError):
        c.read_wesm("https://example.invalid/WESM.csv")


def test_onemeter_select_limits_the_directories_read():
    class Client:
        def list_keys(self, prefix, delimiter="/"):
            if prefix == c.ONEMETER_PREFIX:
                return [], [f"{c.ONEMETER_PREFIX}{n}/" for n in ("A", "B", "C")]
            return [], []

    out = c.read_onemeter_directories(Client(), select=lambda names: ["B"])
    assert list(out) == ["B"]
    assert out["B"]["n_sampled"] == 0
