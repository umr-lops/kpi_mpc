"""Monitoring figure and web page of the KPI-1d (Hs effective WV vs WW3).

Port of the notebook ``display_KPI1b_1d_wrt_time.ipynb`` of the
``sar-mpc/kpi1bd`` repository: it reads the
``kpi_output_<sat>_<wv>_<YYYYMMDD>.txt`` files written by ``kpihs`` and
displays the KPI and its associated PIs (envelop, number of colocations,
bias) as a function of the start date of the analysed 30-day period.

The command writes into the web directory:

- ``kpi1d_hs_wv_wrt_time.png`` — the static 5-panel figure (matplotlib);
- ``index.html`` — the public page, with:

  * the static figure,
  * one **interactive** figure per panel (Plotly, self-contained: zoom,
    pan, and hover of every point at the native — daily — resolution),
    displayed in tabs.  By default only the two latest satellites
    (S1C/S1D, see :data:`DEFAULT_VISIBLE_SERIES` and
    ``--default-series``) are shown; toggling the other series in the
    legend widens the x-axis to the visible series,
  * a table of the latest values per series.

The page opens with a diagnostic of the input data over the last 60 days
(see :mod:`kpimpc.kpidiag`).  Each long-term figure overlays a bold
**rolling median** per series (see :func:`rolling_trend`).

::

    export KPIMPC_DATA_ROOT=/legacy/project/cersat/public
    kpiplot --input-dir <kpi_1d>/v8percentile95 --web-dir <http>/kpi

``matplotlib`` and ``plotly`` are optional dependencies (extra ``plot``):
they are imported only when the figure / web page is drawn, so the KPI
computation commands do not require them.
"""

from __future__ import annotations

import argparse
import datetime
import glob
import html
import json
import logging
import os
import re
from string import Template
from typing import Any

import numpy as np

_TIME_RE = re.compile(r"^\d{2}:\d{2}:\d{2}$")

from kpimpc.config import DATA_ROOT, DIR_L2F_WV_DAILY, OUTPUTDIR_KPI_1D
from kpimpc.kpidiag import (
    DEGRADED_IPF,
    DIAG_DAYS,
    WITHOUT_IPF_CSV,
    diagnostic_section,
    series_without_ipf,
)

#: Name of the static figure written in the web directory.
FIGURE_NAME = "kpi1d_hs_wv_wrt_time.png"
#: Name of the web page written in the web directory.
WEB_PAGE_NAME = "index.html"
#: Default input directory (outputs of ``kpihs``, version v8percentile95).
DEFAULT_INPUT_DIR = os.path.join(OUTPUTDIR_KPI_1D, "v8percentile95")
#: Default web directory (public page of the MPC Sentinel-1 KPI).
DEFAULT_WEB_DIR = os.path.join(
    DATA_ROOT, "cache", "public", "http", "mpc-sentinel1", "kpi"
)

#: Default length (days) of the centred window of the median trend.
TREND_WINDOW_DAYS = 31
#: Series shown by default in the interactive figures (the two latest
#: satellites).  The other series stay listed in the legend: a legend
#: click shows them back and the x-axis then spans the visible series.
DEFAULT_VISIBLE_SERIES: tuple[str, ...] = (
    "S1C_wv1",
    "S1C_wv2",
    "S1D_wv1",
    "S1D_wv2",
)
#: Padding (fraction of the x range, minimum 1 day) around the extent
#: of the visible series, shared by the initial range and the legend
#: click handler (client side).
X_RANGE_PAD = 0.02

#: Figure panels: (panel id, data key, title, ylabel, ylim or None,
#: hline or None).  The id indexes the panel (unique); the key indexes
#: the data (the two KPI panels share the key "kpi").
PANELS: tuple[
    tuple[str, str, str, str, tuple[float, float] | None, float | None], ...
] = (
    ("kpi", "kpi", "KPI", "KPI %", None, 95.0),
    ("kpi_zoom", "kpi", "KPI zoom", "KPI %", (90.0, 100.0), 95.0),
    (
        "env",
        "env",
        "envelop",
        "envelop (95 % percentile of |bias|) [m]",
        None,
        None,
    ),
    ("nb", "nb", "vect_nb", "nb WV used for the KPI", None, None),
    ("bias", "bias", "bias KPI", "bias [m]", None, None),
)
#: Panels (data keys) that get the bold rolling trend curve.  The count
#: ("nb") is left without trend.
TREND_KEYS: tuple[str, ...] = ("kpi", "env", "bias")

#: Per-series colors, shared by the static and the interactive figures
#: (order: alphabetical series names, matplotlib tab10).
SERIES_COLORS: dict[str, str] = {
    "S1A_wv1": "#1f77b4",
    "S1A_wv2": "#ff7f0e",
    "S1B_wv1": "#2ca02c",
    "S1B_wv2": "#d62728",
    "S1C_wv1": "#9467bd",
    "S1C_wv2": "#8c564b",
    "S1D_wv1": "#e377c2",
    "S1D_wv2": "#7f7f7f",
}
_FALLBACK_COLORS = [
    "#17becf",
    "#bcbd22",
    "#9edae5",
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
]

_HTML_TEMPLATE = Template(
    """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Sentinel-1 MPC — KPI-1d monitoring</title>
<style>
:root { --bg:#0f1117; --card:#171a23; --border:#2e3248;
        --text:#d5dae3; --muted:#8892a4; --accent:#4fc3f7; }
* { box-sizing:border-box; }
body { background:var(--bg); color:var(--text); margin:0; padding:24px 20px 60px;
       font-family:'Segoe UI',-apple-system,Roboto,sans-serif; line-height:1.5; }
.container { max-width:1100px; margin:0 auto; }
header { border-bottom:1px solid var(--border); padding-bottom:14px; margin-bottom:24px; }
h1 { color:#fff; font-size:1.45em; margin:0 0 6px; }
.subtitle { color:var(--muted); font-size:0.95em; margin:0; }
.subtitle b { color:var(--text); }
.card { background:var(--card); border:1px solid var(--border); border-radius:10px;
        padding:14px; }
img.plot { width:100%; height:auto; border-radius:6px; background:#fff; }
h2 { font-size:1.15em; color:#fff; margin:28px 0 12px; }
table { width:100%; border-collapse:collapse; font-size:0.88em; }
th, td { padding:6px 10px; border-bottom:1px solid var(--border); text-align:right; }
th:first-child, td:first-child { text-align:left; }
th { color:var(--muted); font-weight:600; }
.tabs { display:flex; flex-wrap:wrap; gap:6px; margin-bottom:10px; }
.tabbtn { background:var(--bg); color:var(--muted); border:1px solid var(--border);
          border-radius:6px; padding:6px 14px; cursor:pointer; font-size:0.9em; }
.tabbtn:hover { color:var(--text); }
.tabbtn.active { background:var(--accent); border-color:var(--accent);
                 color:#0f1117; font-weight:600; }
.tabs .hint { margin:0; align-self:center; }
.tabpanel { display:none; }
.tabpanel.active { display:block; }
.plotdiv { width:100%; height:520px; }
.hint { color:var(--muted); font-size:0.85em; margin:0 0 10px; }
a { color:var(--accent); }
footer { color:var(--muted); font-size:0.8em; margin-top:28px; }
code { color:var(--accent); }
</style>
</head>
<body>
<div class="container">
<header>
<h1>Sentinel-1 MPC — KPI-1d monitoring</h1>
<p class="subtitle">WV VV effective <b>Hs</b> (2D-cutoff) bias with respect to WW3 —
KPI-1d and associated PIs (envelop, number of colocations, bias) as a function of
the start date of the analysed 30-day period. Updated $now.</p>
</header>
$diagnostic
<h2>Long-term KPI</h2>
<div class="card">
<p class="hint">One figure per panel: drag to zoom, double-click to reset,
scroll to zoom, hover a point for its values (native daily resolution).
The bold line is the rolling median
($trend_desc); clicking a series in the legend toggles it.
$default_note</p>
$toggle
<div class="tabs">$tabbuttons</div>
$tabpanels
</div>
<h2>Latest KPI values, all units</h2>
<div class="card">
<table>
<tr><th>unit / WV</th><th>period end</th><th>KPI</th><th>envelop</th>
<th>nb</th><th>bias</th></tr>
$table
</table>
</div>
<h2>Static figure</h2>
<div class="card">
<img class="plot" src="$figure" alt="KPI-1d monitoring figure (static)">
<p class="hint">5-panel figure with the bold rolling median
($trend_desc) per series.
<a href="$figure">Open the PNG</a>.</p>
</div>
<footer>
Source: <code>$input_dir</code> ($n_files files, $n_corrupt corrupt) —
generated by <code>kpiplot</code> (umr-lops/kpi_mpc).
The values and figures produced here are a replica of the MPC production
chain (steps b) and c), run officially at the ECE / CLS server).
</footer>
</div>
<script>
$plotlyjs
</script>
<script>
$plotscripts
</script>
</body>
</html>
"""
)


def read_kpi_outputs(
    input_dir: str,
) -> tuple[dict[str, dict[str, list[Any]]], int]:
    """Read the ``kpi_output_*.txt`` files of *input_dir*.

    Returns ``(series, n_corrupt)`` where *series* maps
    ``"<sat>_<wv>"`` to a dict of lists (``sta``, ``sto``, ``kpi``,
    ``env``, ``nb``, ``bias``, ``std``) sorted by the start date of the
    analysed period.  A file whose first line cannot be parsed is
    counted as corrupt and skipped.  The dates may or may not carry an
    ``HH:MM:SS`` time, and the bias / std may be absent (``n/a``).
    """
    series: dict[str, dict[str, list[Any]]] = {}
    n_corrupt = 0
    pattern = os.path.join(input_dir, "kpi_output_*_wv*_20*.txt")
    for ff in sorted(glob.glob(pattern)):
        stem = os.path.basename(ff)
        stem = stem[len("kpi_output_") : -len(".txt")]
        line = ""
        try:
            sat, wv, _end = stem.rsplit("_", 2)
            with open(ff) as fid:
                line = fid.readline().strip()
            vals = line.split()
            if len(vals) < 5:
                raise ValueError("too few values")
            kpi_v = float(vals[0])
            i = 1
            sta = datetime.datetime.strptime(vals[i], "%Y-%m-%d")
            i += 1
            if _TIME_RE.match(vals[i]):
                i += 1
            sto = datetime.datetime.strptime(vals[i], "%Y-%m-%d")
            i += 1
            if _TIME_RE.match(vals[i]):
                i += 1
            env = float(vals[i])
            nb = int(vals[i + 1])
            i += 2
            bias = float(vals[i]) if i < len(vals) else float("nan")
            i += 1
            std = float(vals[i]) if i < len(vals) else float("nan")
        except (ValueError, IndexError) as exc:
            logging.warning("corrupt file %s: %r (%s)", ff, line, exc)
            n_corrupt += 1
            continue
        s = series.setdefault(
            f"{sat}_{wv}",
            {
                "sta": [],
                "sto": [],
                "kpi": [],
                "env": [],
                "nb": [],
                "bias": [],
                "std": [],
            },
        )
        s["sta"].append(sta)
        s["sto"].append(sto)
        s["kpi"].append(kpi_v)
        s["env"].append(env)
        s["nb"].append(nb)
        s["bias"].append(bias)
        s["std"].append(std)
    for s in series.values():
        order = np.argsort([d.toordinal() for d in s["sta"]], kind="stable")
        for key in s:
            s[key] = [s[key][i] for i in order]
    return series, n_corrupt


def rolling_trend(
    sta: list[datetime.datetime],
    values: list[float],
    window_days: int = TREND_WINDOW_DAYS,
) -> tuple[list[datetime.datetime], list[float]]:
    """Rolling median of *values* vs *sta*, in a centred window.

    For every date with a finite value, the median of the finite values
    less than ``window_days / 2`` days away.  The curve therefore never
    leaves the range of the data (a polynomial fit overshoots at the ends
    of the series and around short anomalies).

    Returns ``(trend_dates, trend_values)`` (empty when the series has
    fewer than 2 finite values).
    """
    x = np.array([d.toordinal() for d in sta], dtype=float)
    y = np.asarray(values, dtype=float)
    ok = np.isfinite(y)
    if ok.sum() < 2:
        return [], []
    x, y = x[ok], y[ok]
    trend = [
        float(np.median(y[np.abs(x - xi) <= window_days / 2.0])) for xi in x
    ]
    return [d for d, keep in zip(sta, ok) if keep], trend


def _series_color(name: str, index: int) -> str:
    """Color of *name* (fixed palette, deterministic fallback)."""
    return SERIES_COLORS.get(name, _FALLBACK_COLORS[index % 8])


def make_figure(
    series: dict[str, dict[str, list[Any]]],
    output_png: str,
    trend: dict[str, dict[str, tuple[list, list]]] | None = None,
) -> None:
    """Write the 5-panel static figure of *series* to *output_png*.

    *trend* maps a data key ("kpi", "env", "bias") to per-series
    ``(dates, values)`` trend curves drawn as bold lines.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    all_sta = [d for s in series.values() for d in s["sta"]]
    mindate = min(all_sta)
    maxdate = max(all_sta)
    fig, axes = plt.subplots(len(PANELS), 1, figsize=(12, 9), dpi=150)
    names = sorted(series)
    for ax, (_pid, key, title, ylabel, ylim, _hline) in zip(axes, PANELS):
        for idx, name in enumerate(names):
            s = series[name]
            c = _series_color(name, idx)
            ax.plot(s["sta"], s[key], ".", ms=3, label=name, color=c)
            if trend and key in trend and name in trend[key]:
                td, tv = trend[key][name]
                ax.plot(td, tv, "-", lw=2.5, color=c, alpha=0.9, zorder=3)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(True)
        ax.legend(ncol=4)
        ax.set_xlim(mindate, maxdate)
        if ylim is not None:
            ax.set_ylim(*ylim)
        if key == "kpi":
            ax.axhline(y=95, lw=1, c="m")
    axes[-1].set_xlabel("start date of the 30-day period")
    fig.tight_layout()
    fig.savefig(output_png)
    plt.close(fig)


def _fmt(value: float, fmt: str) -> str:
    """Format *value*, or ``n/a`` when it is not finite."""
    if value is None or not np.isfinite(value):
        return "n/a"
    return fmt.format(value)


def _latest_table(series: dict[str, dict[str, list[Any]]]) -> str:
    """One table row per series, with the latest values."""
    rows = []
    for name in sorted(series):
        s = series[name]
        i = len(s["sta"]) - 1
        rows.append(
            "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td>"
            "<td>{}</td><td>{}</td></tr>".format(
                html.escape(name),
                s["sto"][i].strftime("%Y-%m-%d"),
                _fmt(s["kpi"][i], "{:.1f} %"),
                _fmt(s["env"][i], "{:.2f} m"),
                s["nb"][i],
                _fmt(s["bias"][i], "{:+.2f} m"),
            )
        )
    return "\n".join(rows)


def _js_date(d: datetime.datetime) -> str:
    return d.strftime("%Y-%m-%d")


def _hidden_series(
    series: dict[str, dict[str, list[Any]]],
    default_series: tuple[str, ...],
) -> set[str]:
    """Series left hidden in the interactive figures at first display.

    The series listed in *default_series* are the visible ones; the
    others are hidden (but stay clickable in the legend).  When none of
    *default_series* is present, nothing is hidden.
    """
    wanted = {n for n in default_series if n in series}
    if not wanted:
        return set()
    return set(series) - wanted


def _panel_figures(
    series: dict[str, dict[str, list[Any]]],
    trend: dict[str, dict[str, tuple[list, list]]] | None = None,
    default_series: tuple[str, ...] = DEFAULT_VISIBLE_SERIES,
) -> dict[str, dict[str, Any]]:
    """Plotly data / layout of each panel (one entry per panel key).

    The series not listed in *default_series* are created with
    ``visible: "legendonly"`` (not drawn at first display but still
    listed in the legend, so the user can toggle them on) and the
    initial x-axis range spans the visible series only (the client-side
    ``plotly_restyle`` handler keeps the range in sync with the visible
    series on every toggle).
    """
    names = sorted(series)
    hidden = _hidden_series(series, default_series)
    all_sta = [d for s in series.values() for d in s["sta"]]
    # the hline shape spans the full data range (it is clipped by the
    # viewport when the axis is narrower)
    shape_x0, shape_x1 = _js_date(min(all_sta)), _js_date(max(all_sta))
    vis_sta = [
        d for n, s in series.items() for d in s["sta"] if n not in hidden
    ]
    if vis_sta:
        x0, x1 = min(vis_sta), max(vis_sta)
        pad = datetime.timedelta(
            days=max(1.0, X_RANGE_PAD * (x1 - x0).total_seconds() / 86400.0)
        )
        x0d, x1d = _js_date(x0 - pad), _js_date(x1 + pad)
    else:
        x0d, x1d = shape_x0, shape_x1
    out: dict[str, dict[str, Any]] = {}
    for pid, key, title, ylabel, ylim, hline in PANELS:
        traces = []
        for idx, name in enumerate(names):
            s = series[name]
            c = _series_color(name, idx)
            # one entry per point: (period end, KPI, envelop, nb, bias)
            custom = [
                [
                    _js_date(s["sto"][i]),
                    s["kpi"][i],
                    s["env"][i],
                    s["nb"][i],
                    s["bias"][i],
                ]
                for i in range(len(s["sta"]))
            ]
            traces.append(
                {
                    "x": [_js_date(d) for d in s["sta"]],
                    "y": s[key],
                    "mode": "markers",
                    "type": "scatter",
                    "name": name,
                    "legendgroup": name,
                    "showlegend": True,
                    # hidden series stay in the legend (toggleable) but are
                    # not drawn on the plot: "legendonly", not false
                    # (false would remove them from the legend entirely)
                    "visible": "legendonly" if name in hidden else True,
                    "marker": {"size": 5, "color": c, "opacity": 0.75},
                    "customdata": custom,
                    "hovertemplate": (
                        "<b>%{x}</b> (period end %{customdata[0]})<br>"
                        "KPI: %{customdata[1]:.2f} %<br>"
                        "envelop: %{customdata[2]:.2f} m<br>"
                        "nb: %{customdata[3]}<br>"
                        "bias: %{customdata[4]:+.2f} m"
                        "<extra>" + name + "</extra>"
                    ),
                }
            )
            if trend and key in trend and name in trend[key]:
                td, tv = trend[key][name]
                traces.append(
                    {
                        "x": [_js_date(d) for d in td],
                        "y": tv,
                        "mode": "lines",
                        "type": "scatter",
                        "name": name,
                        "legendgroup": name,
                        "showlegend": False,
                        "visible": "legendonly" if name in hidden else True,
                        "line": {"width": 3.5, "color": c},
                        "hoverinfo": "skip",
                    }
                )
        layout: dict[str, Any] = {
            "title": title,
            "margin": {"l": 60, "r": 30, "t": 55, "b": 55},
            "height": 520,
            "dragmode": "zoom",
            "paper_bgcolor": "#171a23",
            "plot_bgcolor": "#171a23",
            "font": {"color": "#d5dae3"},
            "xaxis": {
                "title": "start date of the 30-day period",
                "gridcolor": "#2e3248",
                "range": [x0d, x1d],
            },
            "yaxis": {"title": ylabel, "gridcolor": "#2e3248"},
            "legend": {"orientation": "h", "yanchor": "bottom", "y": 1.01},
        }
        if ylim is not None:
            layout["yaxis"]["range"] = list(ylim)
        if hline is not None:
            layout["shapes"] = [
                {
                    "type": "line",
                    "x0": shape_x0,
                    "x1": shape_x1,
                    "y0": hline,
                    "y1": hline,
                    "line": {"color": "magenta", "width": 1},
                }
            ]
        out[pid] = {"data": traces, "layout": layout}
    return out


def _ipf_toggle(
    series: dict[str, dict[str, list[Any]]],
    without: dict[str, dict[str, list[Any]]],
    trend: dict[str, dict[str, tuple[list, list]]] | None,
    default_series: tuple[str, ...],
    window_days: int,
) -> tuple[str, str]:
    """``(html, javascript)`` of the button with / without the degraded IPF.

    *without* holds the affected series only.  The button swaps the points
    and the trend of these series in all the long-term figures.
    """
    if not without:
        return "", ""
    merged = {**series, **without}
    merged_trend = {
        key: {
            name: rolling_trend(s["sta"], s[key], window_days)
            for name, s in merged.items()
        }
        for key in (trend or {})
    }
    swap = {}
    for pid, fig in _panel_figures(
        merged, merged_trend, default_series
    ).items():
        hit = [
            (i, tr)
            for i, tr in enumerate(fig["data"])
            if tr["name"] in without
        ]
        swap[pid] = {
            "idx": [i for i, _tr in hit],
            "x": [tr["x"] for _i, tr in hit],
            "y": [tr["y"] for _i, tr in hit],
            "customdata": [tr.get("customdata", []) for _i, tr in hit],
        }
    page = (
        f'<div class="tabs"><span class="hint">IPF {DEGRADED_IPF} data '
        '(degraded swell, <a href="https://sar-mpc.eu/disclaimers/422">'
        "ESA disclaimers 422</a> / "
        '<a href="https://sar-mpc.eu/disclaimers/423">423</a>):</span>'
        '<button class="tabbtn ipfbtn active" data-ipf="with">with'
        "</button>"
        '<button class="tabbtn ipfbtn" data-ipf="without">without'
        "</button>"
        f'<a class="hint" href="{WITHOUT_IPF_CSV}">values without (CSV)</a>'
        "</div>"
    )
    script = (
        "var IPF_WITHOUT = "
        + json.dumps(swap)
        + """;
var IPF_WITH = {};
Object.keys(IPF_WITHOUT).forEach(function (pid) {
    var gd = document.getElementById('plot-' + pid);
    var idx = IPF_WITHOUT[pid].idx;
    var take = function (key) {
        return idx.map(function (i) { return gd.data[i][key] || []; });
    };
    IPF_WITH[pid] = {idx: idx, x: take('x'), y: take('y'),
                     customdata: take('customdata')};
});
document.querySelectorAll('.ipfbtn').forEach(function (b) {
    b.addEventListener('click', function () {
        document.querySelectorAll('.ipfbtn').forEach(function (o) {
            o.classList.toggle('active', o === b);
        });
        var src = b.dataset.ipf === 'without' ? IPF_WITHOUT : IPF_WITH;
        Object.keys(src).forEach(function (pid) {
            var s = src[pid];
            Plotly.restyle('plot-' + pid,
                {x: s.x, y: s.y, customdata: s.customdata}, s.idx);
        });
    });
});"""
    )
    return page, script


def make_web_page(
    series: dict[str, dict[str, list[Any]]],
    input_dir: str,
    n_corrupt: int,
    output_html: str,
    figure_name: str = FIGURE_NAME,
    trend: dict[str, dict[str, tuple[list, list]]] | None = None,
    trend_window_days: int = TREND_WINDOW_DAYS,
    default_series: tuple[str, ...] = DEFAULT_VISIBLE_SERIES,
    diagnostic: tuple[str, str] = ("", ""),
    without_ipf: dict[str, dict[str, list[Any]]] | None = None,
) -> None:
    """Write the ``index.html`` page (static figure + interactive tabs).

    The interactive figures show by default only the series listed in
    *default_series* (see :data:`DEFAULT_VISIBLE_SERIES`); the others
    are hidden but stay clickable in the legend, and the x-axis range
    always spans the currently visible series (a ``plotly_restyle``
    handler re-fits the range on every toggle; the toggle itself is
    applied by plotly through the restyle pipeline, after the
    ``plotly_legendclick`` event has already fired with the old
    visibility).
    """
    from plotly.offline import get_plotlyjs

    n_files = sum(len(s["sta"]) for s in series.values())
    trend_desc = f"{trend_window_days}-day centred window"
    hidden = sorted(_hidden_series(series, default_series))
    shown = sorted(set(series) - set(hidden))
    if hidden:
        default_note = (
            "By default only "
            + ", ".join(html.escape(n) for n in shown)
            + " are shown; click the legend entries ("
            + ", ".join(html.escape(n) for n in hidden)
            + ") to toggle the other series — the x-axis always spans "
            "the visible series."
        )
    else:
        default_note = ""
    # one tab per panel (the two KPI panels share the data key "kpi" but
    # have distinct limits, so each panel gets its own unique id)
    tabbuttons = []
    tabpanels = []
    scripts = []
    for pid, _key, title, _ylabel, _ylim, _hline in PANELS:
        active = " active" if pid == "kpi" else ""
        tabbuttons.append(
            f'<button class="tabbtn{active}" data-tab="{pid}">{html.escape(title)}</button>'
        )
        tabpanels.append(
            f'<div class="tabpanel{active}" id="{pid}">'
            f'<div class="plotdiv" id="plot-{pid}"></div></div>'
        )
        fig = _panel_figures(series, trend, default_series)[pid]
        # the plotly_restyle handler is bound synchronously right after the
        # newPlot call: plotly initialises the div (and exposes its .on()
        # event emitter) synchronously during newPlot, so it cannot be bound
        # beforehand (div.on is not a function) and the newPlot promise is
        # not used (it does not always settle).
        # The x-range is recomputed on plotly_restyle, NOT on
        # plotly_legendclick: plotly fires plotly_legendclick BEFORE the
        # visibility toggle is applied (the toggle is deferred by
        # config.doubleClickDelay, 500 ms by default, to disambiguate
        # single from double clicks) and is then applied through the
        # restyle pipeline, which emits plotly_restyle only after
        # gd.data[i].visible has been updated.
        data_js = json.dumps(fig["data"])
        layout_js = json.dumps(fig["layout"])
        scripts.append(
            'Plotly.newPlot("plot-'
            + pid
            + '", '
            + data_js
            + ", "
            + layout_js
            + ", {scrollZoom: true, displaylogo: false});"
            + "(function () {"
            + "var gd = document.getElementById('plot-"
            + pid
            + "');"
            + "if (gd && typeof gd.on === 'function') {"
            + "gd.on('plotly_restyle', function () {"
            + "updateXRange('"
            + pid
            + "');"
            + "});"
            + "}"
            + "})();"
        )
    tab_js = (
        """
function showTab(pid) {
    document.querySelectorAll('.tabpanel:not(.dtabpanel)').forEach(function (p) {
        p.classList.remove('active');
    });
    document.querySelectorAll('.tabbtn:not(.dtabbtn):not(.ipfbtn)').forEach(function (b) {
        b.classList.remove('active');
    });
    document.getElementById(pid).classList.add('active');
    var btn = document.querySelector('.tabbtn[data-tab="' + pid + '"]');
    if (btn) {
        btn.classList.add('active');
        var plot = document.getElementById('plot-' + pid);
        if (plot && window.Plotly) {
            Plotly.Plots.resize(plot);
        }
    }
}
document.querySelectorAll('.tabbtn:not(.dtabbtn):not(.ipfbtn)').forEach(function (b) {
    b.addEventListener('click', function () { showTab(b.dataset.tab); });
});
// on every legend toggle (applied through plotly's restyle pipeline,
// which emits plotly_restyle once gd.data[i].visible is up to date),
// the x-axis spans the visible series (widens when S1A/S1B are shown,
// narrows when they are hidden)
function updateXRange(pid) {
    var gd = document.getElementById('plot-' + pid);
    if (!gd || !gd.data || !window.Plotly) { return; }
    var lo = Infinity, hi = -Infinity;
    gd.data.forEach(function (tr) {
        // "drawn on the plot" = visible is true (or unset); both false and
        // "legendonly" mean the trace is not drawn
        if (tr.visible === false || tr.visible === 'legendonly' || !tr.x) { return; }
        tr.x.forEach(function (x) {
            var t = Date.parse(x);
            if (t < lo) { lo = t; }
            if (t > hi) { hi = t; }
        });
    });
    if (lo === Infinity || hi === -Infinity) { return; }
    var day = 86400000;
    var pad = Math.max(day, """
        + str(X_RANGE_PAD)
        + """ * (hi - lo));
    var fmt = function (t) { return new Date(t).toISOString().slice(0, 10); };
    var range = [fmt(lo - pad), fmt(hi + pad)];
    var cur = gd.layout && gd.layout.xaxis && gd.layout.xaxis.range;
    // avoid a redundant relayout when the range does not change
    if (cur && cur.length === 2 && cur[0] === range[0] && cur[1] === range[1]) {
        return;
    }
    Plotly.relayout(gd, {'xaxis.range': range});
}
// the restyle handler is attached per-plot right after newPlot (see the
// scripts below): plotly only exposes the div's .on() event emitter once
// the plot has been initialised, so it cannot be bound before the newPlot
// call.
"""
    )
    toggle, toggle_js = _ipf_toggle(
        series, without_ipf or {}, trend, default_series, trend_window_days
    )
    page = _HTML_TEMPLATE.substitute(
        toggle=toggle,
        now=datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        figure=html.escape(figure_name),
        table=_latest_table(series),
        input_dir=html.escape(input_dir),
        n_files=n_files,
        n_corrupt=n_corrupt,
        diagnostic=diagnostic[0],
        trend_desc=html.escape(trend_desc),
        default_note=default_note,
        tabbuttons="\n".join(tabbuttons),
        tabpanels="\n".join(tabpanels),
        plotlyjs=get_plotlyjs(),
        plotscripts="\n".join([tab_js, *scripts, toggle_js, diagnostic[1]]),
    )
    with open(output_html, "w", encoding="utf-8") as fid:
        fid.write(page)


def get_parser() -> argparse.ArgumentParser:
    """Command-line parser of ``kpiplot``."""
    parser = argparse.ArgumentParser(
        prog="kpiplot",
        description=(
            "KPI-1d monitoring: read the kpi_output files written by "
            "kpihs and publish the static figure (PNG) and the web page "
            "(index.html: static figure + one interactive Plotly figure "
            "per panel, with a bold rolling median per series, and a "
            "diagnostic of the L2F data over the last days)"
        ),
    )
    parser.add_argument(
        "--input-dir",
        default=DEFAULT_INPUT_DIR,
        help="directory of the kpi_output_*.txt files [default: %(default)s]",
    )
    parser.add_argument(
        "--web-dir",
        default=DEFAULT_WEB_DIR,
        help="directory of the public page (PNG + index.html) [default: %(default)s]",
    )
    parser.add_argument(
        "--figure-name",
        default=FIGURE_NAME,
        help="name of the static PNG figure [default: %(default)s]",
    )
    parser.add_argument(
        "--trend-window-days",
        type=int,
        default=TREND_WINDOW_DAYS,
        help="length in days of the centred window of the median trend "
        "[default: %(default)s]",
    )
    parser.add_argument(
        "--default-series",
        default=",".join(DEFAULT_VISIBLE_SERIES),
        help="comma-separated series shown by default in the interactive "
        "figures; the others are hidden but stay clickable in the legend "
        "and the x-axis spans the visible series [default: %(default)s]",
    )
    parser.add_argument(
        "--diag-days",
        type=int,
        default=DIAG_DAYS,
        help="number of days of the data diagnostic, 0 to skip it "
        "[default: %(default)s]",
    )
    parser.add_argument(
        "--diag-l2f-dir",
        default=DIR_L2F_WV_DAILY,
        help="directory of the daily WV L2F files read by the data "
        "diagnostic [default: %(default)s]",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="processes reading the L2F files [default: %(default)s]",
    )
    parser.add_argument("--verbose", action="store_true", default=False)
    return parser


def entrypoint() -> None:
    root = logging.getLogger()
    if root.handlers:
        for handler in root.handlers:
            root.removeHandler(handler)
    args = get_parser().parse_args()
    fmt = "%(asctime)s %(levelname)s %(filename)s(%(lineno)d) %(message)s"
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(level=level, format=fmt, datefmt="%d/%m/%Y %H:%M:%S")

    series, n_corrupt = read_kpi_outputs(args.input_dir)
    if not series:
        logging.error("no kpi_output file found in %s", args.input_dir)
        raise SystemExit(1)
    logging.info(
        "read %d file(s) in %d series (%d corrupt)",
        sum(len(s["sta"]) for s in series.values()),
        len(series),
        n_corrupt,
    )
    trend = {
        key: {
            name: rolling_trend(
                s["sta"],
                s[key],
                args.trend_window_days,
            )
            for name, s in series.items()
        }
        for key in TREND_KEYS
    }
    default_series = tuple(
        n.strip() for n in args.default_series.split(",") if n.strip()
    )
    os.makedirs(args.web_dir, exist_ok=True)
    output_png = os.path.join(args.web_dir, args.figure_name)
    make_figure(series, output_png, trend)
    logging.info("figure: %s", output_png)
    diagnostic = ("", "")
    if args.diag_days > 0:
        try:
            diagnostic = diagnostic_section(
                series,
                args.web_dir,
                args.diag_l2f_dir,
                args.diag_days,
                args.workers,
            )
        except Exception:  # the KPI page must be published anyway
            logging.exception("data diagnostic failed")
            diagnostic = (
                "<h2>Data diagnostic</h2><p>Not available: the diagnostic "
                "failed, see the kpiplot log.</p>",
                "",
            )
    without_ipf = {}
    if args.diag_days > 0:
        try:
            without_ipf = series_without_ipf(
                series, args.web_dir, args.diag_l2f_dir, args.workers
            )
        except Exception:  # the KPI page must be published anyway
            logging.exception("KPI without IPF %s failed", DEGRADED_IPF)
    output_html = os.path.join(args.web_dir, WEB_PAGE_NAME)
    make_web_page(
        series,
        args.input_dir,
        n_corrupt,
        output_html,
        args.figure_name,
        trend,
        args.trend_window_days,
        default_series,
        diagnostic,
        without_ipf,
    )
    logging.info("web page: %s", output_html)


if __name__ == "__main__":
    entrypoint()
