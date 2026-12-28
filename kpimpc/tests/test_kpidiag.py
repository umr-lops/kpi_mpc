# tests/test_kpidiag.py
"""kpidiag: daily statistics, flags, events and HTML of the diagnostic."""

import datetime
import os

import numpy as np
import pytest
import xarray

from kpimpc import kpidiag
from kpimpc.kpidiag import (
    diagnostic_section,
    find_events,
    flag_records,
    kpi_without_flagged,
    load_records,
    read_l2f_day,
)

TODAY = datetime.date(2026, 6, 30)


def day(i):
    return TODAY - datetime.timedelta(days=i)


def write_l2f(root, sat, d, ipf="004.03", bias=0.2, n=300, ww3=True):
    """Synthetic daily L2F file: *n* WV1 observations over the ocean."""
    rng = np.random.default_rng(d.toordinal())
    hs = np.full(n, 2.0)
    pair = np.stack([hs + bias + rng.normal(0, 0.5, n), hs], axis=1)
    model = hs if ww3 else np.full(n, np.nan)
    one = np.ones((n, 1))
    ds = xarray.Dataset(
        {
            "oswIncidenceAngle": (("t", "o"), 23.0 * one),
            "pol": (("t",), np.array(["vv"] * n)),
            "ww3_effective_2Dcutoff_hs": (("t",), model),
            "s1_effective_hs_2Dcutoff": (("t",), hs + bias),
            "oswXA_hs_ww3spec_firstSARpartition": (("t", "dataset"), pair),
            "oswLat": (("t", "o"), 10.0 * one),
            "dist2coastKM": (("t",), np.full(n, 500.0)),
            "oswLandFlag": (("t", "o"), 0.0 * one),
            "oswNrcs": (("t", "o"), -6.5 * one),
            "oswAzCutoff": (("t", "o"), 200.0 * one),
        }
    )
    folder = os.path.join(root, d.strftime("%Y/%j"))
    os.makedirs(folder, exist_ok=True)
    name = f"{sat}_WV_L2F_enriched_LOPS_{d:%Y%m%d}_daily_IPF_{ipf}.nc"
    path = os.path.join(folder, name)
    ds.to_netcdf(path, engine="h5netcdf")
    return path


def record(i, bias=0.2, ipf="004.03", n=300, n_ww3=None, spread=0.5):
    """Record of the day *i* days ago, without going through a file."""
    diff = bias + spread * np.linspace(-1, 1, n)
    return {
        "sat": "S1C",
        "wv": "wv1",
        "day": day(i),
        "ipf": ipf,
        "diff": diff,
        "n_ocean": 300 if n_ww3 is not None else n,
        "n_ww3": n if n_ww3 is None else n_ww3,
        "n": n,
        "bias": bias,
        "sar_hs": 2.0 + bias,
        "ww3_hs": 2.0,
        "nrcs": -6.5,
        "azc": 200.0,
    }


def make_series(end, kpi=96.0, env=1.2):
    sto = datetime.datetime.combine(end, datetime.time())
    return {
        "sta": [sto - datetime.timedelta(days=30)],
        "sto": [sto],
        "kpi": [kpi],
        "env": [env],
        "nb": [9000],
        "bias": [0.2],
        "std": [0.5],
    }


def test_read_l2f_day(tmp_path):
    path = write_l2f(str(tmp_path), "S1C", TODAY)
    wv1, wv2 = read_l2f_day(path)
    assert (wv1["sat"], wv1["wv"], wv1["ipf"]) == ("S1C", "wv1", "004.03")
    assert wv1["day"] == TODAY
    assert wv1["n"] == wv1["n_ocean"] == 300
    assert wv1["bias"] == pytest.approx(0.2, abs=0.1)
    assert wv2["n"] == 0 and np.isnan(wv2["bias"])


def test_read_l2f_day_single_observation(tmp_path):
    # production case: S1D 2026-09-08 holds one observation
    path = write_l2f(str(tmp_path), "S1D", TODAY, ipf="unknown", n=1)
    assert read_l2f_day(path)[0]["n"] == 1


def test_read_l2f_day_unreadable(tmp_path):
    bad = tmp_path / "S1C_WV_L2F_enriched_LOPS_20260630_daily_IPF_1.nc"
    bad.write_text("not a netCDF")
    assert read_l2f_day(str(bad)) == []


def test_flag_bias_shift_and_ipf():
    records = [record(i) for i in range(10, 60)]
    records += [record(i, bias=1.2, ipf="004.11") for i in range(5, 10)]
    # too few points to be tested alone, but same shifted version
    records.append(record(4, bias=1.2, ipf="004.11", n=20))
    refs = flag_records(records, TODAY)
    ref = refs["S1C_wv1"]
    assert ref["ipf"] == "004.03"
    assert ref["bias"] == pytest.approx(0.2)
    flagged = {r["day"] for r in records if "bias" in r["flags"]}
    assert flagged == {day(i) for i in range(4, 10)}
    events = find_events(records, refs, day(59), day(4))
    (event,) = (e for e in events if e["kind"] == "bias")
    assert (event["start"], event["stop"]) == (day(9), day(4))
    assert "SAR side" in event["text"]
    assert "IPF 004.11 (usual 004.03)" in event["text"]


def test_shifted_ipf_without_usable_observation():
    # production case: S1D 2026-10-15, IPF 004.11, no OSW measurement
    records = [record(i) for i in range(10, 60)]
    records += [record(i, bias=1.2, ipf="004.11") for i in (5, 6)]
    records.append(record(20, ipf="004.11", n=0, n_ww3=0))
    refs = flag_records(records, TODAY)
    assert "bias" not in records[-1]["flags"]
    events = find_events(records, refs, day(59), day(5))
    assert [e["start"] for e in events if e["kind"] == "bias"] == [day(6)]


def test_other_ipf_without_shift_is_not_flagged():
    records = [record(i) for i in range(10, 60)]
    records += [record(i, ipf="004.20") for i in range(5, 10)]
    flag_records(records, TODAY)
    assert not any(r["flags"] for r in records)


def test_flag_ww3_coverage_and_missing_day():
    records = [record(i) for i in range(3, 60) if i not in (20, 30, 40)]
    records.append(record(20, n=0, n_ww3=0))  # WW3 missing
    records.append(record(30, n=40))  # few observations
    records.append(record(1, n=0, n_ww3=0))  # WW3 not there yet
    refs = flag_records(records, TODAY)
    events = find_events(records, refs, day(59), day(3))
    found = {(e["kind"], e["start"]) for e in events}
    assert found == {
        ("ww3", day(20)),
        ("coverage", day(30)),
        ("nofile", day(40)),
        ("pending", day(1)),
    }


def test_kpi_without_flagged_removes_the_envelope_inflation():
    records = [record(i) for i in range(1, 121) if not 50 <= i < 60]
    records += [record(i, bias=1.5, ipf="004.11") for i in range(50, 60)]
    flag_records(records, TODAY)
    kpi, env = kpi_without_flagged(records, TODAY)
    # |0.2 +- 0.5|: 95th percentile, not inflated by the 1.5 m days
    assert env == pytest.approx(0.65, abs=0.02)
    assert kpi == pytest.approx(95.0, abs=1.0)
    for r in records:
        r["flags"] = set()
    assert kpi_without_flagged(records, TODAY)[1] > 1.3


def test_kpi_without_flagged_no_data():
    assert np.isnan(kpi_without_flagged([], TODAY)[0])


def test_diagnostic_section(tmp_path):
    root = str(tmp_path / "l2f")
    for i in range(1, 40):
        shifted = 10 <= i < 14
        write_l2f(
            root,
            "S1C",
            day(i),
            ipf="004.11" if shifted else "004.03",
            bias=1.2 if shifted else 0.2,
        )
    assert len(load_records(root, day(39), TODAY)) == 2 * 39
    series = {"S1C_wv1": make_series(day(5))}
    page, js = diagnostic_section(
        series, str(tmp_path), root, days=30, today=TODAY
    )
    assert "Data diagnostic: last 30 days" in page
    assert f"{day(13)} to {day(10)}" in page
    assert "SAR side" in page
    assert 'Plotly.newPlot("dplot-wv1"' in js
    assert "NaN" not in js
    lines = (tmp_path / kpidiag.CSV_NAME).read_text().splitlines()
    assert lines[0].startswith("sat,wv,day,ipf")
    assert len(lines) == 1 + 2 * 39


def test_diagnostic_section_without_l2f(tmp_path):
    series = {"S1C_wv1": make_series(day(5))}
    page, js = diagnostic_section(
        series, str(tmp_path), str(tmp_path / "none"), today=TODAY
    )
    assert "No L2F file found" in page
    assert js == ""


def _ipf_case(tmp_path, monkeypatch):
    """45 days of L2F, 4 of them in the degraded IPF, and three KPIs."""
    monkeypatch.setattr(kpidiag, "DEGRADED_IPF_DAYS", (day(13), day(10)))
    root = str(tmp_path / "l2f")
    for i in range(1, 46):
        bad = 10 <= i < 14
        write_l2f(
            root,
            "S1C",
            day(i),
            ipf="004.11" if bad else "004.03",
            bias=1.5 if bad else 0.2,
        )
    ends = [day(20), day(5), day(2)]
    parts = [make_series(e, kpi=80.0) for e in ends]
    series = {
        "S1C_wv1": {k: [p[k][0] for p in parts] for k in parts[0]},
        "S1A_wv1": make_series(day(5)),
    }
    return root, series


def test_series_without_ipf(tmp_path, monkeypatch):
    root, series = _ipf_case(tmp_path, monkeypatch)
    out = kpidiag.series_without_ipf(series, str(tmp_path), root, today=TODAY)
    assert list(out) == ["S1C_wv1"]
    # KPI older than the degraded data: copied
    assert out["S1C_wv1"]["kpi"][0] == 80.0
    # the others are recomputed without the 4 days (26 days of 300 obs)
    assert out["S1C_wv1"]["kpi"][1] > 90
    assert out["S1C_wv1"]["nb"][1] == 26 * 300
    assert out["S1C_wv1"]["bias"][1] == pytest.approx(0.2, abs=0.03)
    # the input is not modified
    assert series["S1C_wv1"]["kpi"] == [80.0] * 3


def test_series_without_ipf_cache(tmp_path, monkeypatch):
    root, series = _ipf_case(tmp_path, monkeypatch)
    web = str(tmp_path)
    first = kpidiag.series_without_ipf(series, web, root, today=TODAY)
    # later on, the values come from the CSV: no L2F file is read
    later = TODAY + datetime.timedelta(days=60)
    again = kpidiag.series_without_ipf(series, web, "none", today=later)
    assert again["S1C_wv1"]["kpi"] == first["S1C_wv1"]["kpi"]
    # an unreadable cache is recomputed
    (tmp_path / kpidiag.WITHOUT_IPF_CSV).write_text("series,end\na,b\n")
    again = kpidiag.series_without_ipf(series, web, root, today=later)
    assert again["S1C_wv1"]["kpi"] == first["S1C_wv1"]["kpi"]


def test_series_without_ipf_not_affected(tmp_path):
    series = {"S1C_wv1": make_series(day(5))}
    assert kpidiag.series_without_ipf(series, str(tmp_path), "none") == {}
