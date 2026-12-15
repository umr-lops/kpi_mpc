# tests/test_kpiplot.py
"""kpiplot: read of the kpi_output files, figure and web page."""

import datetime
import os

import pytest

from kpimpc.kpiplot import (
    FIGURE_NAME,
    WEB_PAGE_NAME,
    make_figure,
    make_web_page,
    read_kpi_outputs,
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


def test_make_web_page(tmp_path):
    d = make_input_dir(tmp_path)
    series, n_corrupt = read_kpi_outputs(d)
    html_ff = str(tmp_path / "index.html")
    make_web_page(series, d, n_corrupt, html_ff, "other.png")
    content = open(html_ff).read()
    assert '<img class="plot" src="other.png"' in content
    assert "S1A_wv1" in content
    assert "2021-05-31" in content
    assert "1 corrupt" in content


def test_entrypoint(tmp_path, monkeypatch):
    from kpimpc import kpiplot

    d = make_input_dir(tmp_path)
    web = str(tmp_path / "web")
    monkeypatch.setattr(
        kpiplot.argparse.ArgumentParser,
        "parse_args",
        lambda self: type(
            "A",
            (),
            {
                "input_dir": d,
                "web_dir": web,
                "figure_name": FIGURE_NAME,
                "verbose": False,
            },
        )(),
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
        lambda self: type(
            "A",
            (),
            {
                "input_dir": d,
                "web_dir": str(tmp_path / "web"),
                "figure_name": FIGURE_NAME,
                "verbose": False,
            },
        )(),
    )
    with pytest.raises(SystemExit):
        kpiplot.entrypoint()
