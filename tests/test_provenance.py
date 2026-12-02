"""Tests for the packaged EPT provenance table and the decision read from it."""

import sys

import numpy as np
import pytest

from lidar_tools import census, dsm_functions, provenance


def _name(verdict):
    table = provenance._load()[1]
    return next(n for n, r in table.items() if r["ept_vertical"] == verdict)


def test_table_rows_are_keyed_and_use_known_tokens():
    pytest.importorskip("groundcontrol")
    from groundcontrol.crs import NAD83_REALIZATIONS

    meta, table = provenance._load()
    assert int(meta["rows"]) == len(table) > 2000
    known = set(provenance.GEOID_REFERENCED) | set(provenance.FEET_VERDICTS) | {"mixed"}
    for row in table.values():
        assert row["ept_vertical"] in known | {"unresolved"}
        assert row["ept_etag"]
        best = row["best_realization"]
        assert best in NAD83_REALIZATIONS or best.startswith("non-NAD83:")


def test_table_counts_are_physically_plausible():
    # Most 3DEP EPT is NAVD88. A build or join error would move this share.
    table = provenance._load()[1]
    orthometric = sum(r["ept_vertical"] == "orthometric" for r in table.values())
    assert 0.9 < orthometric / len(table) < 0.99


@pytest.mark.parametrize(
    "verdict, expected",
    [
        ("orthometric", True),
        ("ellipsoidal_geoid_applied_at_build", False),
        ("ellipsoidal_source", False),
    ],
)
def test_matching_etag_decides_from_the_table(verdict, expected):
    name = _name(verdict)
    out = provenance.ept_vertical_decision(name, provenance.ept_row(name)["ept_etag"])
    assert out["source"] == "table"
    assert out["geoid_referenced"] is expected
    assert out["usable"]


@pytest.mark.parametrize(
    "name, etag, reason",
    [
        ("not_a_resource", "x", "no_table_row"),
        (None, "changed", "etag_changed"),
        (None, "", "etag_unreadable"),
    ],
)
def test_table_defers_to_the_live_check(name, etag, reason):
    name = name or _name("orthometric")
    out = provenance.ept_vertical_decision(name, etag)
    assert (out["source"], out["reason"]) == ("live_check", reason)
    assert out["geoid_referenced"] is None
    assert out["usable"]


def test_unresolved_row_defers_to_the_live_check():
    name = _name("unresolved")
    out = provenance.ept_vertical_decision(name, provenance.ept_row(name)["ept_etag"])
    assert (out["source"], out["reason"]) == ("live_check", "verdict_unresolved")


def _measured(geoid, separable=True):
    return {
        "geoid_referenced": geoid,
        "separable": separable,
        "reference": "DEM",
        "median_diff_m": 0.0 if geoid else -30.0,
        "expected_undulation_m": -30.0,
    }


TABLE_GEOID = {
    "source": "table",
    "reason": "",
    "geoid_referenced": True,
    "verdict": "orthometric",
    "ept_name": "E",
}
NO_TABLE = {"source": "live_check", "reason": "no_table_row"}


def test_table_and_check_must_agree():
    # A mixed build reads as orthometric in the table and ellipsoidal in this AOI
    with pytest.raises(ValueError, match="differently from the rest"):
        provenance.resolve_ept_vertical(TABLE_GEOID, _measured(False))
    out = provenance.resolve_ept_vertical(TABLE_GEOID, _measured(True))
    assert (out["geoid_referenced"], out["decided_by"]) == (True, "table+check")


@pytest.mark.parametrize(
    "measured, message",
    [(None, "too few pixels"), (_measured(False, separable=False), "")],
)
def test_table_decides_where_the_check_cannot(measured, message):
    out = provenance.resolve_ept_vertical(TABLE_GEOID, measured, message)
    assert (out["geoid_referenced"], out["decided_by"]) == (True, "table")


def test_check_decides_without_a_table_row():
    out = provenance.resolve_ept_vertical(NO_TABLE, _measured(False))
    assert (out["geoid_referenced"], out["decided_by"]) == (False, "check")


@pytest.mark.parametrize(
    "measured, message, match",
    [
        (None, "too few pixels", "too few pixels"),
        (_measured(True, separable=False), "", "too small to separate"),
    ],
)
def test_neither_source_can_decide(measured, message, match):
    with pytest.raises(ValueError, match=match):
        provenance.resolve_ept_vertical(NO_TABLE, measured, message)


def test_feet_refusal_survives_an_unreadable_etag():
    name = _name("feet_as_meters")
    assert provenance.ept_vertical_decision(name, "")["usable"] is False


def test_small_sample_is_inconclusive_and_no_signature_is_an_error():
    with pytest.raises(dsm_functions.VerticalCheckInconclusive):
        dsm_functions.datum_shift_required(0.0, 5, -30.0)
    with pytest.raises(ValueError) as caught:
        dsm_functions.datum_shift_required(-15.0, 1000, -30.0)
    assert not isinstance(caught.value, dsm_functions.VerticalCheckInconclusive)


@pytest.mark.parametrize("verdict", provenance.FEET_VERDICTS)
def test_feet_rows_are_not_usable(verdict):
    name = _name(verdict)
    out = provenance.ept_vertical_decision(name, provenance.ept_row(name)["ept_etag"])
    assert out["usable"] is False
    assert out["geoid_referenced"] is None


MIXED_IN_UNITS = (
    "USGS_LPC_WI_VilasCo_2013_LAS_2019",
    "FL_FranklinCo_2007",
    "FL_OkaloosaCo_2008",
)


@pytest.mark.parametrize("name", MIXED_IN_UNITS)
def test_a_resource_mixed_in_units_is_not_usable(name):
    out = provenance.ept_vertical_decision(name, provenance.ept_row(name)["ept_etag"])
    assert out["usable"] is False
    assert out["geoid_referenced"] is None
    assert provenance.ept_vertical_decision(name, "")["usable"] is False


def test_only_the_three_known_resources_are_mixed_in_units():
    _, rows = provenance._load()
    found = {
        name
        for name, row in rows.items()
        if row["ept_vertical_basis"] == provenance.MIXED_UNITS_BASIS
    }
    assert found == set(MIXED_IN_UNITS)


def test_a_resource_mixed_in_geoid_goes_to_the_check():
    name = "ARRA-CA_GoldenGate_2010"
    out = provenance.ept_vertical_decision(name, provenance.ept_row(name)["ept_etag"])
    assert out["usable"] is True
    assert out["source"] == "live_check"
    assert out["reason"] == "verdict_mixed"


def test_feet_row_with_changed_etag_returns_to_the_live_check():
    out = provenance.ept_vertical_decision(_name("feet_as_meters"), "rebuilt")
    assert out["usable"] is True
    assert out["reason"] == "etag_changed"


def test_usgs_13_tile_names_use_the_northwest_corner():
    assert dsm_functions.usgs_13_tile_names(-122.5, 47.5, -122.1, 47.9) == ["n48w123"]
    assert dsm_functions.usgs_13_tile_names(-122.5, 47.5, -121.5, 47.9) == [
        "n48w123",
        "n48w122",
    ]
    assert dsm_functions.usgs_13_tile_names(144.7, 13.2, 144.9, 13.4) == ["n14e144"]


def test_datum_check_refuses_without_a_geoid_grid():
    # PROJ returns exactly 0.0 outside the grids, and the signatures then coincide
    with pytest.raises(ValueError, match="no NAVD88 geoid grid"):
        dsm_functions.datum_shift_required(0.5, 1000, 0.0)


def test_census_names_its_missing_dependency(monkeypatch):
    monkeypatch.setitem(sys.modules, "groundcontrol", None)
    with pytest.raises(RuntimeError, match="needs groundcontrol"):
        census.census("unused.csv")


def test_an_area_with_both_signatures_is_refused():
    both = np.concatenate([np.full(700, 0.1), np.full(300, -32.0)])
    with pytest.raises(ValueError, match="two ways"):
        dsm_functions.raise_if_sample_splits(both, -32.0)


def test_a_few_outliers_at_the_other_signature_are_allowed():
    few = np.concatenate([np.full(950, 0.1), np.full(50, -32.0)])
    dsm_functions.raise_if_sample_splits(few, -32.0)


def test_a_part_in_feet_is_refused_though_the_median_passes():
    # 500 m of terrain in feet reads about 1,140 m high
    feet = np.concatenate([np.full(800, 0.1), np.full(200, 1140.0)])
    with pytest.raises(ValueError, match="feet labeled as meters"):
        dsm_functions.raise_if_sample_splits(feet, -32.0)


def test_a_part_in_feet_is_refused_where_the_geoid_is_small():
    feet = np.concatenate([np.full(800, 0.1), np.full(200, 1140.0)])
    with pytest.raises(ValueError, match="feet labeled as meters"):
        dsm_functions.raise_if_sample_splits(feet, -2.0)


def test_both_signatures_is_not_tested_where_they_overlap():
    dsm_functions.raise_if_sample_splits(np.full(1000, 1.0), -2.0)


def test_a_small_sample_stays_with_the_inconclusive_path():
    small = np.array([0.1] * 60 + [-32.0] * 10)
    dsm_functions.raise_if_sample_splits(small, -32.0)
    with pytest.raises(dsm_functions.VerticalCheckInconclusive):
        dsm_functions.datum_shift_required(0.1, small.size, -32.0)


@pytest.mark.parametrize("excess", [4.0, 20.0, 45.0])
def test_an_excess_that_buildings_and_trees_explain_passes(excess):
    # The UW campus example holds 28 percent of its bare pixels 3 to 50 m high
    urban = np.concatenate([np.full(700, 0.1), np.full(300, excess)])
    dsm_functions.raise_if_sample_splits(urban, -27.0)


def test_a_far_part_is_refused_in_an_ellipsoidal_build():
    feet = np.concatenate([np.full(800, -27.0), np.full(200, 1100.0)])
    with pytest.raises(ValueError, match="feet labeled as meters"):
        dsm_functions.raise_if_sample_splits(feet, -27.0)


def test_a_surface_that_dropped_is_not_called_feet():
    # an open pit 80 m deep over 15 percent of the bare ground
    pit = np.concatenate([np.full(850, 0.1), np.full(150, -80.0)])
    dsm_functions.raise_if_sample_splits(pit, -17.0)


def test_a_far_part_needs_only_the_small_share():
    feet = np.concatenate([np.full(850, 0.1), np.full(150, 1140.0)])
    with pytest.raises(ValueError, match="feet labeled as meters"):
        dsm_functions.raise_if_sample_splits(feet, -27.0)


@pytest.mark.parametrize("undulation", [-27.0, 0.0])
@pytest.mark.parametrize("spread", [5.0, 8.0])
def test_even_scatter_about_the_signature_is_not_called_feet(spread, undulation):
    # Steep ground against a coarse reference scatters both ways
    noisy = np.random.default_rng(0).normal(0.0, spread, 5000)
    dsm_functions.raise_if_sample_splits(noisy, undulation)
