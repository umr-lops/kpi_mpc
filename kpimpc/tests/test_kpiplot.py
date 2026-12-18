# tests/test_kpiplot.py
"""kpiplot: read of the kpi_output files, figures, trend and web page."""

import datetime
import os

import pytest

from kpimpc.kpiplot import (
    DEFAULT_VISIBLE_SERIES,
    FIGURE_NAME,
    TREND_DEGREE,
    TREND_WINDOW_DAYS,
    WEB_PAGE_NAME,
    make_figure,
    make_web_page,
    read_kpi_outputs,
    rolling_trend,
)


def write_output(directory, sat, wv, enddate, line):
    ff = os.path.join(directory, f"kpi_output_{sat}_{wv}_{enddate}.txt")
    with open(ff, "w") as fid:
        fid.write(line + "\n")
    return ff


def make_input_dir(tmp_path):
    d = str(tmp_path / "kpi")
    os.makedirs(d)
    write_output(
        d,
        "S1A",
        "wv1",
        "20210501",
        "96.1 2021-03-31 00:00:00 2021-04-30 00:00:00 1.2 1000 0.10 0.50",
    )
    write_output(
        d,
        "S1A",
        "wv1",
        "20210601",
        # 8 values: the two extra ones (ref bias / std) are ignored
        "97.0 2021-04-30 00:00:00 2021-05-31 00:00:00 1.3 1001 -0.20 0.51 0.1 0.4",
    )
    write_output(
        d,
        "S1B",
        "wv2",
        "20210501",
        "90.5 2021-03-31 00:00:00 2021-04-30 00:00:00 1.5 900 0.30 0.70",
    )
    # corrupt file: too few values
    write_output(d, "S1B", "wv1", "20210501", "90.5 2021-03-31")
    return d


def _fake_trend(series):
    """One constant trend curve per series, for the KPI / env / bias keys."""
    out = {}
    for key in ("kpi", "env", "bias"):
        per = {}
        for name, s in series.items():
            per[name] = ([s["sta"][-1]], [float(s[key][-1])])
        out[key] = per
    return out


def test_read_kpi_outputs(tmp_path):
    d = make_input_dir(tmp_path)
    series, n_corrupt = read_kpi_outputs(d)
    assert n_corrupt == 1
    assert sorted(series) == ["S1A_wv1", "S1B_wv2"]
    s = series["S1A_wv1"]
    assert s["sta"] == [
        datetime.datetime(2021, 3, 31),
        datetime.datetime(2021, 4, 30),
    ]
    assert s["kpi"] == [96.1, 97.0]
    assert s["env"] == [1.2, 1.3]
    assert s["nb"] == [1000, 1001]
    assert s["bias"] == [0.10, -0.20]
    assert s["std"] == [0.50, 0.51]


def test_read_kpi_outputs_empty(tmp_path):
    d = str(tmp_path / "empty")
    os.makedirs(d)
    series, n_corrupt = read_kpi_outputs(d)
    assert series == {}
    assert n_corrupt == 0


def test_make_figure(tmp_path):
    d = make_input_dir(tmp_path)
    series, _ = read_kpi_outputs(d)
    png = str(tmp_path / "out.png")
    make_figure(series, png)
    assert os.path.getsize(png) > 10_000


def test_make_figure_with_trend(tmp_path):
    d = make_input_dir(tmp_path)
    series, _ = read_kpi_outputs(d)
    png = str(tmp_path / "out_trend.png")
    make_figure(series, png, _fake_trend(series))
    assert os.path.getsize(png) > 10_000


def test_make_web_page(tmp_path):
    d = make_input_dir(tmp_path)
    series, n_corrupt = read_kpi_outputs(d)
    html_ff = str(tmp_path / "index.html")
    make_web_page(series, d, n_corrupt, html_ff, "other.png")
    content = open(html_ff, encoding="utf-8").read()
    assert '<img class="plot" src="other.png"' in content
    assert "S1A_wv1" in content
    assert "2021-05-31" in content
    assert "1 corrupt" in content
    # interactive part: plotly self-contained + one tab per panel
    assert "plotly" in content.lower()
    assert 'class="tabbtn' in content
    assert "Plotly.newPlot" in content
    assert "KPI zoom" in content


def test_make_web_page_with_trend(tmp_path):
    d = make_input_dir(tmp_path)
    series, n_corrupt = read_kpi_outputs(d)
    html_ff = str(tmp_path / "index.html")
    make_web_page(
        series,
        d,
        n_corrupt,
        html_ff,
        "other.png",
        _fake_trend(series),
        4,
        180,
    )
    content = open(html_ff, encoding="utf-8").read()
    assert "degree-4 polynomial" in content
    assert "180-day backward window" in content


def make_input_dir_mixed(tmp_path):
    """An old S1A series and a new S1C series (daily, 2 points)."""
    d = str(tmp_path / "kpi")
    os.makedirs(d)
    write_output(
        d,
        "S1A",
        "wv1",
        "20210501",
        "96.1 2021-03-31 00:00:00 2021-04-30 00:00:00 1.2 1000 0.10 0.50",
    )
    write_output(
        d,
        "S1C",
        "wv1",
        "20210501",
        "95.0 2021-04-01 00:00:00 2021-05-01 00:00:00 1.1 950 0.05 0.40",
    )
    write_output(
        d,
        "S1C",
        "wv1",
        "20210502",
        "95.2 2021-04-02 00:00:00 2021-05-02 00:00:00 1.1 951 0.05 0.40",
    )
    return d


def test_make_web_page_default_visibility(tmp_path):
    d = make_input_dir_mixed(tmp_path)
    series, n_corrupt = read_kpi_outputs(d)
    html_ff = str(tmp_path / "index.html")
    make_web_page(series, d, n_corrupt, html_ff, "other.png")
    content = open(html_ff, encoding="utf-8").read()
    # S1A (not in DEFAULT_VISIBLE_SERIES) is hidden at first display but
    # stays in the legend (toggleable): "legendonly", not false (false
    # would remove it from the legend entirely)
    assert (
        '"name": "S1A_wv1", "legendgroup": "S1A_wv1", '
        '"showlegend": true, "visible": "legendonly"' in content
    )
    # S1C is shown by default
    assert (
        '"name": "S1C_wv1", "legendgroup": "S1C_wv1", '
        '"showlegend": true, "visible": true' in content
    )
    # the restyle handler keeps the x-axis in sync with the visible
    # series (widens when S1A is toggled on). It listens to
    # plotly_restyle (not plotly_legendclick) because plotly fires
    # plotly_legendclick BEFORE the visibility toggle is applied (the
    # toggle is deferred by config.doubleClickDelay, 500 ms by default,
    # to disambiguate single from double clicks) and is then applied
    # through the restyle pipeline, which emits plotly_restyle only
    # after gd.data[i].visible has been updated.
    # (the plotly bundle embedded in the page also contains the string
    # "plotly_legendclick", so only the page-script binding is checked)
    assert "plotly_restyle" in content
    assert "gd.on('plotly_legendclick'" not in content
    assert "updateXRange" in content
    # the initial x-range spans the visible series only (S1C:
    # 2021-04-01..2021-04-02, plus the 1-day minimum padding)
    assert '"range": ["2021-03-31", "2021-04-03"]' in content
    assert "By default only S1C_wv1 are shown" in content
    # regression: the restyle handler must be bound synchronously right
    # after the newPlot call (the div's .on() emitter only exists once
    # plotly has initialised the plot, which happens during newPlot).
    # Binding it before newPlot crashed the whole script (div.on is not
    # a function) and no figure rendered.
    assert 'Plotly.newPlot("plot-kpi", ' in content
    assert "gd.on('plotly_restyle'" in content
    assert "typeof gd.on === 'function'" in content
    # the broken pre-newPlot bindings must be gone
    assert "div.on('plotly_restyle'" not in content
    assert "div.on('plotly_legendclick'" not in content
    assert "div.addEventListener('plotly_legendclick'" not in content
    # the newPlot promise must not be relied on (it does not always
    # settle, which silently skipped the handler)
    assert ".then(function () {var gd" not in content


def test_make_web_page_default_visibility_fallback(tmp_path):
    # no series of DEFAULT_VISIBLE_SERIES is present: nothing is hidden
    d = make_input_dir(tmp_path)
    series, n_corrupt = read_kpi_outputs(d)
    html_ff = str(tmp_path / "index.html")
    make_web_page(series, d, n_corrupt, html_ff, "other.png")
    content = open(html_ff, encoding="utf-8").read()
    assert '"visible": false' not in content
    assert '"visible": "legendonly"' not in content
    assert "By default only" not in content


def test_rolling_trend_regresses(tmp_path):
    # a straight line must be recovered by the rolling fit
    sta = [
        datetime.datetime(2024, 1, 1) + datetime.timedelta(days=15 * i)
        for i in range(20)
    ]
    values = [90.0 + 0.1 * i for i in range(20)]
    td, tv = rolling_trend(sta, values, degree=5, window_days=365)
    assert len(td) == len(tv) > 0
    assert td[0] <= td[-1]
    # the trend tracks the series at both ends
    assert abs(tv[0] - values[0]) < 0.2
    assert abs(tv[-1] - values[-1]) < 0.2


def test_rolling_trend_skips_short_windows():
    sta = [
        datetime.datetime(2024, 1, 1),
        datetime.datetime(2024, 2, 1),
        datetime.datetime(2025, 6, 1),
    ]
    values = [90.0, 91.0, 92.0]
    # 90-day window: only the middle point has 2+ values in its window
    td, tv = rolling_trend(sta, values, degree=5, window_days=90)
    assert len(td) == len(tv) > 0
    assert td[-1] == sta[1]


def test_rolling_trend_degenerate_cases():
    sta = [datetime.datetime(2024, 1, 1), datetime.datetime(2024, 2, 1)]
    # a single finite value: no trend at all
    td, tv = rolling_trend(
        sta, [90.0, float("nan")], degree=5, window_days=365
    )
    assert td == []
    assert tv == []
    # one value: no trend
    td, tv = rolling_trend(sta[:1], [90.0], degree=5, window_days=365)
    assert td == []
    assert tv == []


def test_rolling_trend_reduces_degree_when_few_points():
    sta = [
        datetime.datetime(2024, 1, 1),
        datetime.datetime(2024, 1, 15),
        datetime.datetime(2024, 2, 1),
    ]
    values = [90.0, 91.0, 90.5]
    # 3 points < degree 5: the degree must be reduced, not crash
    td, tv = rolling_trend(sta, values, degree=5, window_days=365)
    assert len(td) == len(tv) > 0


def test_rolling_trend_unique_dates_mixed_spacing():
    # mixed 15-day and daily spacing (the S1C/S1D production case): each
    # calendar day must carry a single trend value (no overlapping
    # segments, i.e. no sawtooth zig-zag on the bold trend line)
    sta = [
        datetime.datetime(2026, 1, 1) + datetime.timedelta(days=15 * i)
        for i in range(10)
    ]
    last15 = sta[-1]
    sta += [last15 + datetime.timedelta(days=i) for i in range(1, 40)]
    values = [90.0 + 0.05 * i for i in range(len(sta))]
    td, tv = rolling_trend(sta, values, degree=5, window_days=365)
    assert len(td) == len(tv) > 0
    # strictly increasing dates: one value per calendar day
    assert all(b > a for a, b in zip(td, td[1:]))
    # the trend stays inside the data extent
    assert td[0] >= sta[0]
    assert td[-1] <= sta[-1]
    # it ends at the last point
    assert td[-1] == sta[-1]


def _entrypoint_args(d, web):
    return type(
        "A",
        (),
        {
            "input_dir": d,
            "web_dir": web,
            "figure_name": FIGURE_NAME,
            "trend_degree": TREND_DEGREE,
            "trend_window_days": TREND_WINDOW_DAYS,
            "default_series": ",".join(DEFAULT_VISIBLE_SERIES),
            "verbose": False,
        },
    )()


def test_entrypoint(tmp_path, monkeypatch):
    from kpimpc import kpiplot

    d = make_input_dir(tmp_path)
    web = str(tmp_path / "web")
    monkeypatch.setattr(
        kpiplot.argparse.ArgumentParser,
        "parse_args",
        lambda self: _entrypoint_args(d, web),
    )
    kpiplot.entrypoint()
    assert os.path.isfile(os.path.join(web, FIGURE_NAME))
    assert os.path.isfile(os.path.join(web, WEB_PAGE_NAME))


def test_entrypoint_no_data(tmp_path, monkeypatch):
    from kpimpc import kpiplot

    d = str(tmp_path / "empty")
    os.makedirs(d)
    monkeypatch.setattr(
        kpiplot.argparse.ArgumentParser,
        "parse_args",
        lambda self: _entrypoint_args(d, str(tmp_path / "web")),
    )
    with pytest.raises(SystemExit):
        kpiplot.entrypoint()
