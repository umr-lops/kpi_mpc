"""Operator diagnostic of the KPI-1d input data over the last days.

The KPI-1d is a 30-day statistic compared to an envelope computed on the
90 previous days: it reacts slowly, and a short anomaly first lowers the
KPI and then *raises* it (the anomaly inflates the envelope).  This module
goes back to the daily WV L2F files, with the filters of ``kpihs``, to
tell an operator **when** something changed and **which side** moved:

- :func:`load_records`: observations per unit / WV / day / IPF version;
- :func:`daily_table`: daily statistics (SAR - WW3 bias, effective Hs of
  both sides, NRCS, azimuth cut-off, number of observations);
- :func:`flag_records`: bias shifts, missing WW3, low coverage;
- :func:`find_events`: flagged days grouped into readable events;
- :func:`kpi_without_flagged`: KPI recomputed without the flagged data;
- :func:`series_without_ipf`: KPI history without the degraded IPF 004.11;
- :func:`diagnostic_section`: HTML section of the ``kpiplot`` page.
"""

from __future__ import annotations

import csv
import datetime
import glob
import html
import json
import logging
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np

from kpimpc.config import ACTIVE_SAR_UNITS, DIR_L2F_WV_DAILY
from kpimpc.kpi_WV_hs.compute_kpi_1d_v8 import (
    ENVELOP,
    LAT_MAX,
    MIN_DIST_2_COAST,
    PRIOR_PERIOD,
)

#: Number of days displayed in the diagnostic.
DIAG_DAYS = 60
#: Analysed period and envelope period of the KPI-1d (days).
KPI_DAYS = 30
ENVELOPE_DAYS = 30 * PRIOR_PERIOD
#: KPI-1d target line (%).
KPI_TARGET = 95.0
#: A daily bias is flagged when it departs from the reference (median of
#: the loaded days) by more than ``max(BIAS_MIN_SHIFT, BIAS_NSIGMA * s)``,
#: ``s`` being the robust day-to-day standard deviation.
BIAS_MIN_SHIFT = 0.15
BIAS_NSIGMA = 3.5
#: Minimum number of observations to test a daily bias.
MIN_OBS = 100
#: Below this share of observations with WW3, WW3 is flagged as missing.
MIN_WW3_SHARE = 0.8
#: WW3 is normally colocated a few days late: not an anomaly before that.
WW3_DELAY_DAYS = 4
#: Below this share of the median daily count, the coverage is flagged.
MIN_COVERAGE = 0.5
#: Name of the CSV file of the daily statistics, next to the page.
CSV_NAME = "kpi1d_daily_diagnostic.csv"

#: IPF version with a degraded WV swell inversion (ESA disclaimers 422 and
#: 423), and the first / last days of its L2F files: the page can show the
#: KPI without it.
DEGRADED_IPF = "004.11"
DEGRADED_IPF_DAYS = (datetime.date(2026, 10, 15), datetime.date(2026, 10, 29))
#: Name of the CSV file of the KPI without ``DEGRADED_IPF``.  It is also
#: the cache of the older values.
WITHOUT_IPF_CSV = "kpi1d_without_ipf_004.11.csv"
#: The KPIs ending in the last days are always recomputed (WW3 comes late).
RECOMPUTE_DAYS = 25

#: Known events: (unit, first day, last day or None, text, link).
KNOWN_EVENTS: tuple[tuple[str, str, str | None, str, str], ...] = (
    (
        "S1D",
        "2026-10-21",
        "2026-10-23",
        "ESA disclaimer 420: missing WV OSW measurement (IPF 004.11)",
        "https://sar-mpc.eu/disclaimers/420",
    ),
    (
        "S1C",
        "2026-10-21",
        "2026-10-29",
        "ESA disclaimer 422: degraded WV OSW measurement (IPF 004.11)",
        "https://sar-mpc.eu/disclaimers/422",
    ),
    (
        "S1D",
        "2026-10-21",
        "2026-10-28",
        "ESA disclaimer 423: degraded WV OSW measurement (IPF 004.11)",
        "https://sar-mpc.eu/disclaimers/423",
    ),
)

_KPI_KEYS = ("kpi", "env", "nb", "bias")
_VARIABLES = [
    "oswIncidenceAngle",
    "pol",
    "ww3_effective_2Dcutoff_hs",
    "s1_effective_hs_2Dcutoff",
    "oswXA_hs_ww3spec_firstSARpartition",
    "oswLat",
    "dist2coastKM",
    "oswLandFlag",
    "oswNrcs",
    "oswAzCutoff",
]
_COLORS = {"S1A": "#4fc3f7", "S1B": "#81c784", "S1C": "#b39ddb"}
_COLORS["S1D"] = "#ffb74d"
#: Panels of the diagnostic figure: (daily key, y title).
_PANELS = (
    ("bias", "bias SAR-WW3 [m]"),
    ("inside", "in envelope [%]"),
    ("sar_hs", "Hs SAR / WW3 [m]"),
    ("nrcs", "NRCS [dB]"),
    ("azc", "az. cut-off [m]"),
    ("n_ocean", "nb obs"),
)


def _median(values: np.ndarray) -> float:
    ok = values[np.isfinite(values)]
    return float(np.median(ok)) if len(ok) else float("nan")


def read_l2f_day(path: str) -> list[dict[str, Any]]:
    """Read one daily L2F file: one record per WV, ``[]`` if unreadable.

    The filters are those of the KPI-1d.  A record holds the individual
    SAR - WW3 differences (``diff``) and the daily statistics.
    """
    import xarray

    name = os.path.basename(path)
    try:
        sat = name.split("_")[0]
        day = datetime.datetime.strptime(name.split("_")[5], "%Y%m%d").date()
        ipf = name.rsplit("_IPF_", 1)[1][: -len(".nc")]
        with xarray.open_dataset(path, engine="h5netcdf") as full:
            ds = full[_VARIABLES].load()
    except Exception as exc:  # one bad file must not stop the page
        logging.warning("L2F file skipped %s (%s)", path, exc)
        return []
    v = {
        k: np.asarray(ds[k].values, dtype=float).reshape(-1)
        for k in _VARIABLES
        if k not in ("pol", "oswXA_hs_ww3spec_firstSARpartition")
    }
    pair = ds["oswXA_hs_ww3spec_firstSARpartition"].values
    diff = np.asarray(pair[:, 0] - pair[:, 1], dtype=float)
    pol = np.char.lower(ds["pol"].values.astype(str))
    ocean = (
        (pol == "vv")
        & (np.abs(v["oswLat"]) < LAT_MAX)
        & (v["oswLandFlag"] == 0)
        & (v["dist2coastKM"] > MIN_DIST_2_COAST)
    )
    sar_hs = v["s1_effective_hs_2Dcutoff"]
    ww3_hs = v["ww3_effective_2Dcutoff_hs"]
    has_ww3 = np.isfinite(ww3_hs) & (np.abs(ww3_hs) < 50)
    used = has_ww3 & np.isfinite(sar_hs) & (np.abs(diff) < 50)
    inc = v["oswIncidenceAngle"]
    records = []
    for wv, cond in (("wv1", inc < 30), ("wv2", inc > 30)):
        o = ocean & cond
        u = o & used
        n = int(u.sum())
        records.append(
            {
                "sat": sat,
                "wv": wv,
                "day": day,
                "ipf": ipf,
                "diff": diff[u],
                "n_ocean": int(o.sum()),
                "n_ww3": int((o & has_ww3).sum()),
                "n": n,
                "bias": float(diff[u].mean()) if n else float("nan"),
                "sar_hs": float(sar_hs[u].mean()) if n else float("nan"),
                "ww3_hs": float(ww3_hs[u].mean()) if n else float("nan"),
                "nrcs": _median(v["oswNrcs"][o]),
                "azc": _median(v["oswAzCutoff"][o]),
            }
        )
    return records


#: Records already read by this process, by L2F path.
_READ: dict[str, list[dict[str, Any]]] = {}


def load_records(
    l2f_dir: str,
    first: datetime.date,
    last: datetime.date,
    sats: list[str] | None = None,
    workers: int = 1,
) -> list[dict[str, Any]]:
    """Records of the daily L2F files of *sats* from *first* to *last*."""
    paths = []
    for i in range((last - first).days + 1):
        d = first + datetime.timedelta(days=i)
        for sat in sats or ACTIVE_SAR_UNITS:
            pattern = os.path.join(l2f_dir, d.strftime("%Y/%j"), sat + "_*.nc")
            paths += sorted(glob.glob(pattern))
    new = [p for p in paths if p not in _READ]
    if workers > 1 and new:
        with ProcessPoolExecutor(workers) as pool:
            _READ.update(zip(new, pool.map(read_l2f_day, new, chunksize=4)))
    else:
        _READ.update((p, read_l2f_day(p)) for p in new)
    return [r for p in paths for r in _READ[p]]


def _names(records: list[dict[str, Any]]) -> list[str]:
    return sorted({f"{r['sat']}_{r['wv']}" for r in records})


def _of(records: list[dict[str, Any]], name: str) -> list[dict[str, Any]]:
    return [r for r in records if f"{r['sat']}_{r['wv']}" == name]


def flag_records(
    records: list[dict[str, Any]], today: datetime.date
) -> dict[str, dict[str, float]]:
    """Set ``flags`` (set of str) on every record, return the references.

    Flags: ``bias`` (the daily bias departs from the reference, or it
    belongs to a non-dominant IPF version whose pooled bias does),
    ``ww3`` (WW3 missing, older than ``WW3_DELAY_DAYS``), ``pending``
    (WW3 not there yet), ``coverage`` (few observations over the day, all
    IPF versions together; the last two days may still be filling up).

    The references are per series: ``bias``, ``threshold``, ``sar_hs``,
    ``ww3_hs``, ``n_ocean`` (medians) and ``ipf`` (dominant version).
    """
    refs: dict[str, dict[str, Any]] = {}
    for name in _names(records):
        rows = _of(records, name)
        ok = [r for r in rows if r["n"] >= MIN_OBS]
        per_day: Counter = Counter()
        versions: Counter = Counter()
        for r in rows:
            per_day[r["day"]] += r["n_ocean"]
            versions[r["ipf"]] += r["n_ocean"]
        bias = np.array([r["bias"] for r in ok])
        ref: dict[str, Any] = {
            "bias": _median(bias),
            "sar_hs": _median(np.array([r["sar_hs"] for r in ok])),
            "ww3_hs": _median(np.array([r["ww3_hs"] for r in ok])),
            "n_ocean": float(np.median(list(per_day.values()))),
            "ipf": versions.most_common(1)[0][0],
        }
        sigma = 1.4826 * _median(np.abs(bias - ref["bias"]))
        ref["threshold"] = (
            max(BIAS_MIN_SHIFT, BIAS_NSIGMA * sigma)
            if np.isfinite(sigma)
            else BIAS_MIN_SHIFT
        )
        shifted_versions = set()
        for ipf in versions:
            pooled = [r["diff"] for r in rows if r["ipf"] == ipf]
            d = np.concatenate(pooled)
            if (
                ipf != ref["ipf"]
                and len(d) >= MIN_OBS
                and abs(d.mean() - ref["bias"]) > BIAS_MIN_SHIFT
            ):
                shifted_versions.add(ipf)
        for r in rows:
            flags = set()
            age = (today - r["day"]).days
            if (r["n"] and r["ipf"] in shifted_versions) or (
                r["n"] >= MIN_OBS
                and abs(r["bias"] - ref["bias"]) > ref["threshold"]
            ):
                flags.add("bias")
            if r["n_ocean"] and r["n_ww3"] < MIN_WW3_SHARE * r["n_ocean"]:
                flags.add("pending" if age <= WW3_DELAY_DAYS else "ww3")
            if per_day[r["day"]] < MIN_COVERAGE * ref["n_ocean"] and age > 2:
                flags.add("coverage")
            r["flags"] = flags
        refs[name] = ref
    return refs


def daily_table(
    records: list[dict[str, Any]], envelopes: dict[str, float]
) -> list[dict[str, Any]]:
    """Daily rows, with the share inside the envelope (%)."""
    rows = []
    for r in records:
        env = envelopes.get(f"{r['sat']}_{r['wv']}", float("nan"))
        row = {k: v for k, v in r.items() if k != "diff"}
        row["inside"] = (
            100.0 * float((np.abs(r["diff"]) < env).mean())
            if r["n"] >= MIN_OBS and np.isfinite(env)
            else float("nan")
        )
        rows.append(row)
    return sorted(rows, key=lambda r: (r["sat"], r["wv"], r["day"], r["ipf"]))


def compute_kpi(
    records: list[dict[str, Any]], end: datetime.date
) -> dict[str, float]:
    """KPI-1d of *records* (one series) at *end*, defined as in ``kpihs``.

    Returns ``kpi``, ``env``, ``nb`` and ``bias`` (NaN without data).
    """
    start = end - datetime.timedelta(days=KPI_DAYS)
    prior = start - datetime.timedelta(days=ENVELOPE_DAYS)
    kept = [r for r in records if r["n"]]
    ref = [r["diff"] for r in kept if prior <= r["day"] < start]
    cur = [r["diff"] for r in kept if start <= r["day"] < end]
    nan = float("nan")
    out = {"kpi": nan, "env": nan, "nb": 0, "bias": nan}
    if ref:
        out["env"] = float(np.percentile(np.abs(np.concatenate(ref)), ENVELOP))
    if ref and cur:
        diff = np.concatenate(cur)
        out["kpi"] = 100.0 * float((np.abs(diff) < out["env"]).mean())
        out["nb"] = len(diff)
        out["bias"] = float(diff.mean())
    return out


def _read_cache(path: str) -> dict[tuple[str, str], dict[str, float]]:
    """KPIs of a previous run (``WITHOUT_IPF_CSV``), if any."""
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, newline="", encoding="utf-8") as fid:
            return {
                (r["series"], r["end"]): {
                    "kpi": float(r["kpi"]),
                    "env": float(r["env"]),
                    "nb": int(r["nb"]),
                    "bias": float(r["bias"]),
                }
                for r in csv.DictReader(fid)
            }
    except (KeyError, TypeError, ValueError) as exc:
        logging.warning("cache %s ignored (%s)", path, exc)
        return {}


def series_without_ipf(
    series: dict[str, dict[str, list[Any]]],
    web_dir: str,
    l2f_dir: str = DIR_L2F_WV_DAILY,
    workers: int = 1,
    today: datetime.date | None = None,
) -> dict[str, dict[str, list[Any]]]:
    """KPI history of the series affected by ``DEGRADED_IPF``, without it.

    Only the KPIs whose analysed or envelope period holds
    ``DEGRADED_IPF_DAYS`` are recomputed from the L2F files, the other
    points are copied.  The recomputed values are written to
    ``WITHOUT_IPF_CSV`` in *web_dir* and reused by the next runs, except
    the last ``RECOMPUTE_DAYS`` days.  Unaffected series are not
    returned.
    """
    today = today or datetime.date.today()
    span = datetime.timedelta(days=KPI_DAYS + ENVELOPE_DAYS)
    d0, d1 = DEGRADED_IPF_DAYS
    affected = [
        (name, i, s["sto"][i].date())
        for name, s in series.items()
        for i in range(len(s["sto"]))
        if name[:3] in ACTIVE_SAR_UNITS
        and s["sto"][i].date() > d0
        and s["sto"][i].date() - span <= d1
    ]
    if not affected:
        return {}
    path = os.path.join(web_dir, WITHOUT_IPF_CSV)
    cache = _read_cache(path)
    todo = [
        (name, end)
        for name, _i, end in affected
        if (name, str(end)) not in cache
        or (today - end).days <= RECOMPUTE_DAYS
    ]
    if todo:
        ends = [end for _name, end in todo]
        records = load_records(
            l2f_dir, min(ends) - span, max(ends), None, workers
        )
        if not records:
            return {}
        kept = [r for r in records if r["ipf"] != DEGRADED_IPF]
        by_name = {name: _of(kept, name) for name in {n for n, _e in todo}}
        for name, end in todo:
            cache[name, str(end)] = compute_kpi(by_name[name], end)
    out: dict[str, dict[str, list[Any]]] = {}
    lines = []
    for name, i, end in affected:
        new = cache[name, str(end)]
        if name not in out:
            out[name] = {k: list(v) for k, v in series[name].items()}
        for key, value in new.items():
            out[name][key][i] = value
        # not recomputed, and not displayed
        out[name]["std"][i] = float("nan")
        lines.append([name, end, *(new[k] for k in _KPI_KEYS)])
    with open(path, "w", newline="", encoding="utf-8") as fid:
        writer = csv.writer(fid)
        writer.writerow(["series", "end", *_KPI_KEYS])
        writer.writerows(lines)
    return out


def kpi_without_flagged(
    records: list[dict[str, Any]], end: datetime.date
) -> tuple[float, float]:
    """``(KPI, envelope)`` at *end* without the ``bias``-flagged records.

    Same definition as ``kpihs``; the flagged records are removed from
    both the analysed period and the envelope period.
    """
    out = compute_kpi([r for r in records if "bias" not in r["flags"]], end)
    return out["kpi"], out["env"]


def find_events(
    rows: list[dict[str, Any]],
    refs: dict[str, dict[str, Any]],
    first: datetime.date,
    last: datetime.date,
) -> list[dict[str, Any]]:
    """Group the flagged days into events, the most recent first.

    Bias events are per unit / WV; missing WW3, low coverage and days
    without any file are per unit.  Flagged days less than 3 days apart
    belong to the same event.
    """
    found: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        for flag in r["flags"]:
            who = f"{r['sat']}_{r['wv']}" if flag == "bias" else r["sat"]
            found.setdefault((who, flag), []).append(r)
    present = {(r["sat"], r["day"]) for r in rows}
    for sat in sorted({r["sat"] for r in rows}):
        for i in range((last - first).days):
            d = first + datetime.timedelta(days=i)
            if (sat, d) not in present:
                found.setdefault((sat, "nofile"), []).append({"day": d})
    events = []
    for (who, flag), hits in found.items():
        hits.sort(key=lambda r: r["day"])
        groups = [[hits[0]]]
        for r in hits[1:]:
            if (r["day"] - groups[-1][-1]["day"]).days < 3:
                groups[-1].append(r)
            else:
                groups.append([r])
        for g in groups:
            text = _describe(flag, g, refs.get(who))
            events.append(
                {
                    "who": who,
                    "kind": flag,
                    "start": g[0]["day"],
                    "stop": g[-1]["day"],
                    "text": text,
                }
            )
    return sorted(events, key=lambda e: (e["stop"], e["who"]), reverse=True)


def _describe(
    flag: str, hits: list[dict[str, Any]], ref: dict[str, Any] | None
) -> str:
    """One line on an event, with the side (SAR or WW3) that moved."""
    if flag == "nofile":
        return "no L2F file"
    if flag == "pending":
        return "WW3 not colocated yet (normal delay)"
    if flag == "ww3":
        n = sum(r["n_ocean"] for r in hits)
        share = 100.0 * sum(r["n_ww3"] for r in hits) / n if n else 0.0
        return f"WW3 missing: {share:.0f} % of the observations have WW3"
    if flag == "coverage":
        return "fewer than half of the usual observations"
    assert ref is not None
    used = [r for r in hits if r["n"]]
    w = [r["n"] for r in used]
    bias, sar, ww3 = (
        float(np.average([r[k] for r in used], weights=w))
        for k in ("bias", "sar_hs", "ww3_hs")
    )
    dsar, dww3 = sar - ref["sar_hs"], ww3 - ref["ww3_hs"]
    if abs(dsar) > 2 * abs(dww3):
        side = "SAR side"
    elif abs(dww3) > 2 * abs(dsar):
        side = "WW3 side"
    else:
        side = "side unclear"
    text = (
        f"bias {bias:+.2f} m (usual {ref['bias']:+.2f} m); Hs shift: "
        f"SAR {dsar:+.2f} m, WW3 {dww3:+.2f} m: {side}"
    )
    other = sorted({r["ipf"] for r in used} - {ref["ipf"]})
    if other:
        text += f"; IPF {', '.join(other)} (usual {ref['ipf']})"
    return text


def write_csv(rows: list[dict[str, Any]], path: str) -> None:
    """Write the daily statistics to *path*."""
    keys = ["sat", "wv", "day", "ipf", "n_ocean", "n_ww3", "n", "bias"]
    keys += ["inside", "sar_hs", "ww3_hs", "nrcs", "azc", "flags"]
    with open(path, "w", newline="", encoding="utf-8") as fid:
        writer = csv.writer(fid)
        writer.writerow(keys)
        for r in rows:
            line = [r[k] for k in keys[:-1]]
            line = [f"{x:.3f}" if isinstance(x, float) else x for x in line]
            writer.writerow([*line, " ".join(sorted(r["flags"]))])


def _num(value: float) -> float | None:
    """JSON has no NaN: ``None`` leaves a gap in the plot."""
    return round(float(value), 3) if np.isfinite(value) else None


def _figure(
    rows: list[dict[str, Any]],
    refs: dict[str, dict[str, Any]],
    wv: str,
    first: datetime.date,
    last: datetime.date,
) -> dict[str, Any]:
    """Plotly figure of one WV: stacked daily panels on one time axis."""
    traces: list[dict[str, Any]] = []
    grid = "#2e3248"
    layout: dict[str, Any] = {
        "height": 980,
        "margin": {"l": 70, "r": 20, "t": 40, "b": 40},
        "paper_bgcolor": "#171a23",
        "plot_bgcolor": "#171a23",
        "font": {"color": "#d5dae3"},
        "hovermode": "closest",
        "legend": {"orientation": "h", "yanchor": "bottom", "y": 1.01},
        "xaxis": {
            "range": [
                (first - datetime.timedelta(days=1)).isoformat(),
                (last + datetime.timedelta(days=1)).isoformat(),
            ],
            "type": "date",
            "gridcolor": grid,
            "anchor": f"y{len(_PANELS)}",
            "rangeselector": {
                "bgcolor": grid,
                "activecolor": "#546e7a",
                "x": 0.5,
                "xanchor": "center",
                "y": 1.01,
                "buttons": [
                    {
                        "count": (last - first).days,
                        "step": "day",
                        "stepmode": "backward",
                        "label": f"{(last - first).days} days",
                    },
                    {"step": "all", "label": "all the KPI data"},
                ],
            },
        },
        "shapes": [],
    }
    step = 1.0 / len(_PANELS)
    for i, (_key, title) in enumerate(_PANELS):
        layout[f"yaxis{i + 1 if i else ''}"] = {
            "title": {"text": title, "font": {"size": 11}},
            "domain": [1 - (i + 1) * step + 0.02, 1 - i * step],
            "gridcolor": grid,
            "zeroline": False,
        }
    for sat in sorted({r["sat"] for r in rows}):
        mine = [r for r in rows if r["sat"] == sat and r["wv"] == wv]
        if not mine:
            continue
        ref = refs[f"{sat}_{wv}"]
        color = _COLORS.get(sat, "#d5dae3")
        flagged = ["bias" in r["flags"] for r in mine]
        for i, (key, _title) in enumerate(_PANELS):
            curves = [(key, "solid", "")]
            if key == "sar_hs":
                curves = [(key, "solid", " SAR"), ("ww3_hs", "dot", " WW3")]
            elif key == "n_ocean":
                curves = [(key, "solid", ""), ("n_ww3", "dot", " with WW3")]
            for ykey, dash, suffix in curves:
                enough = ykey in ("n_ocean", "n_ww3", "nrcs", "azc")
                traces.append(
                    {
                        "type": "scatter",
                        "mode": "lines+markers",
                        "x": [r["day"].isoformat() for r in mine],
                        "y": [
                            (
                                _num(r[ykey])
                                if enough or r["n"] >= MIN_OBS
                                else None
                            )
                            for r in mine
                        ],
                        "yaxis": f"y{i + 1 if i else ''}",
                        "name": sat,
                        "legendgroup": sat,
                        "showlegend": i == 0,
                        "line": {"color": color, "width": 1.5, "dash": dash},
                        "marker": {
                            "size": [9 if f else 4 for f in flagged],
                            "color": [
                                "#ef5350" if f else color for f in flagged
                            ],
                        },
                        "text": [f"IPF {r['ipf']}, n={r['n']}" for r in mine],
                        "hovertemplate": "%{x}: %{y}<br>%{text}<extra>"
                        + sat
                        + suffix
                        + "</extra>",
                    }
                )
        if np.isfinite(ref["bias"]):
            for sign in (-1, 1):
                y = ref["bias"] + sign * ref["threshold"]
                layout["shapes"].append(
                    {
                        "type": "line",
                        "xref": "paper",
                        "yref": "y",
                        "x0": 0,
                        "x1": 1,
                        "y0": y,
                        "y1": y,
                        "line": {"color": color, "width": 1, "dash": "dash"},
                    }
                )
    return {"data": traces, "layout": layout}


_KIND_LABEL = {
    "bias": ("alert", "bias shift"),
    "ww3": ("alert", "WW3 missing"),
    "nofile": ("alert", "no data"),
    "coverage": ("warn", "low coverage"),
    "pending": ("info", "WW3 pending"),
}

_STYLE = """<style>
.badge { border-radius:4px; padding:1px 8px; font-weight:600; font-size:0.9em;
         white-space:nowrap; }
.badge.ok { background:#1b5e20; color:#fff; }
.badge.warn { background:#ffb300; color:#0f1117; }
.badge.alert { background:#c62828; color:#fff; }
.badge.info { background:#37474f; color:#fff; }
.diag td, .diag th { text-align:left; vertical-align:top; }
.scroll { overflow-x:auto; }
.dplot { width:100%; height:980px; }
</style>"""


def _badge(level: str, text: str) -> str:
    return f'<span class="badge {level}">{html.escape(text)}</span>'


def _status_rows(
    names: list[str],
    series: dict[str, dict[str, list[Any]]],
    records: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    refs: dict[str, dict[str, Any]],
) -> str:
    """Status table: official-like KPI, KPI without the flagged data."""
    out = []
    for name in names:
        s = series.get(name)
        if not s:
            continue
        end = s["sto"][-1].date()
        kpi, env = s["kpi"][-1], s["env"][-1]
        kpi2, env2 = kpi_without_flagged(_of(records, name), end)
        mine = _of(rows, name)
        n_flag = len({r["day"] for r in mine if "bias" in r["flags"]})
        n_day = len({r["day"] for r in mine})
        tested = [r for r in mine if r["n"] >= MIN_OBS]
        last = tested[-1] if tested else None
        if last and "bias" in last["flags"]:
            badge = _badge("alert", "bias shift now")
        elif not np.isfinite(kpi) or kpi < KPI_TARGET:
            badge = _badge("alert", "KPI below target")
        elif np.isfinite(kpi2) and kpi2 < KPI_TARGET:
            badge = _badge("warn", "KPI overestimated")
        elif n_flag:
            badge = _badge("warn", "past anomaly")
        else:
            badge = _badge("ok", "nominal")
        last_txt = "n/a"
        if last:
            last_txt = (
                f"{last['bias']:+.2f} m on {last['day']} "
                f"(usual {refs[name]['bias']:+.2f} m)"
            )

        def fmt(v: float, unit: str, nd: int) -> str:
            return f"{v:.{nd}f} {unit}" if np.isfinite(v) else "n/a"

        out.append(
            f"<tr><td>{html.escape(name)}</td><td>{badge}</td>"
            f"<td>{fmt(kpi, '%', 1)} (envelope {fmt(env, 'm', 2)})</td>"
            f"<td>{fmt(kpi2, '%', 1)} (envelope {fmt(env2, 'm', 2)})</td>"
            f"<td>{last_txt}</td><td>{n_flag} / {n_day}</td></tr>"
        )
    return "\n".join(out)


def _event_rows(
    events: list[dict[str, Any]], first: datetime.date, last: datetime.date
) -> str:
    """Rows of the event table; overlapping known events are linked."""
    out = []
    for e in events:
        level, label = _KIND_LABEL[e["kind"]]
        known = []
        for sat, k0, k1, text, url in KNOWN_EVENTS:
            d0 = datetime.date.fromisoformat(k0)
            d1 = datetime.date.fromisoformat(k1) if k1 else last
            if (
                e["kind"] == "bias"
                and e["who"].startswith(sat)
                and d0 <= e["stop"]
                and d1 >= e["start"]
            ):
                known.append(
                    f'<a href="{html.escape(url)}">{html.escape(text)}</a>'
                )
        when = str(e["start"])
        if e["stop"] != e["start"]:
            when += f" to {e['stop']}"
        detail = "<br>".join([html.escape(e["text"]), *known])
        out.append(
            f'<tr><td style="white-space:nowrap">{when}</td><td>{html.escape(e["who"])}</td>'
            f"<td>{_badge(level, label)}</td><td>{detail}</td></tr>"
        )
    if not out:
        out.append(
            f'<tr><td colspan="4">No anomaly from {first} to {last}.</td></tr>'
        )
    return "\n".join(out)


def diagnostic_section(
    series: dict[str, dict[str, list[Any]]],
    web_dir: str,
    l2f_dir: str = DIR_L2F_WV_DAILY,
    days: int = DIAG_DAYS,
    workers: int = 1,
    today: datetime.date | None = None,
) -> tuple[str, str]:
    """``(html, javascript)`` of the diagnostic of the last *days* days.

    Also writes ``CSV_NAME`` in *web_dir*.  The days needed by the
    KPI (30 + 90) are read as well: they give the references and the KPI
    without the flagged data.
    """
    today = today or datetime.date.today()
    first = today - datetime.timedelta(days=days)
    ends = [s["sto"][-1].date() for s in series.values()]
    ends = [e for e in ends if e > first] or [today]
    # everything the latest KPIs depend on: an anomaly older than *days*
    # may still bias their envelope
    oldest = min(ends) - datetime.timedelta(days=KPI_DAYS + ENVELOPE_DAYS)
    oldest = min(oldest, first)
    records = load_records(l2f_dir, oldest, today, None, workers)
    if not records:
        return (
            '<h2>Data diagnostic</h2><div class="card"><p>'
            + _badge("alert", "not available")
            + f" No L2F file found in <code>{html.escape(l2f_dir)}</code>."
            + "</p></div>"
        ), ""
    refs = flag_records(records, today)
    names = _names(records)
    envelopes = {n: series[n]["env"][-1] for n in names if n in series}
    rows = daily_table(records, envelopes)
    # the current day has no complete file yet
    events = find_events(
        rows, refs, oldest, today - datetime.timedelta(days=2)
    )
    write_csv(rows, os.path.join(web_dir, CSV_NAME))
    buttons, panels, scripts = [], [], []
    for wv in ("wv1", "wv2"):
        active = " active" if wv == "wv1" else ""
        buttons.append(
            f'<button class="tabbtn dtabbtn{active}" data-dtab="{wv}">'
            f"{wv.upper()}</button>"
        )
        panels.append(
            f'<div class="tabpanel dtabpanel{active}" id="diag-{wv}">'
            f'<div class="dplot" id="dplot-{wv}"></div></div>'
        )
        fig = _figure(rows, refs, wv, first, today)
        scripts.append(
            f'Plotly.newPlot("dplot-{wv}", {json.dumps(fig["data"])}, '
            f'{json.dumps(fig["layout"])}, {{displaylogo: false}});'
        )
    scripts.append(
        """document.querySelectorAll('.dtabbtn').forEach(function (b) {
    b.addEventListener('click', function () {
        document.querySelectorAll('.dtabbtn').forEach(function (o) {
            o.classList.toggle('active', o === b);
        });
        document.querySelectorAll('.dtabpanel').forEach(function (p) {
            p.classList.toggle('active', p.id === 'diag-' + b.dataset.dtab);
        });
        Plotly.Plots.resize(document.getElementById('dplot-' + b.dataset.dtab));
    });
});"""
    )
    section = f"""{_STYLE}
<h2>Data diagnostic: last {days} days</h2>
<div class="card">
<div class="scroll"><table class="diag">
<tr><th>unit / WV</th><th>status</th><th>latest KPI</th>
<th>KPI without flagged data</th><th>latest daily bias</th>
<th>flagged days in the KPI</th></tr>
{_status_rows(names, series, records, rows, refs)}
</table></div>
<p class="hint">The envelope comes from the 90 days before the analysed 30 days:
an anomaly first lowers the KPI, then inflates the envelope and
<b>raises</b> it. "KPI without flagged data" removes the bias-flagged days from
both periods. Target: {KPI_TARGET:.0f} %.</p>
</div>
<h2>Events since {oldest} (all the data used by the latest KPI)</h2>
<div class="card scroll"><table class="diag">
<tr><th>days</th><th>unit</th><th>type</th><th>what the data show</th></tr>
{_event_rows(events, oldest, today)}
</table></div>
<h2>Daily data</h2>
<div class="card">
<div class="tabs">{"".join(buttons)}</div>
{"".join(panels)}
<p class="hint">Red points: bias-flagged. Dashed lines: alert limits of each unit.
Dotted curves: WW3 Hs, and observations with WW3. "In envelope" uses the envelope of
the latest KPI. Same filters as the KPI-1d.
<a href="{CSV_NAME}">Daily values (CSV)</a>.</p>
<div class="scroll"><table class="diag">
<tr><th>what you see</th><th>likely origin</th></tr>
<tr><td>SAR Hs moves, WW3 Hs does not, both units together</td>
<td>L2 processor (IPF) change: check the version in the tooltip and the
<a href="https://sar-mpc.eu/disclaimers/">ESA disclaimers</a></td></tr>
<tr><td>SAR Hs moves on one unit only, with NRCS or azimuth cut-off</td>
<td>instrument or calibration of that unit</td></tr>
<tr><td>WW3 Hs moves, SAR Hs does not</td><td>WW3 forcing or run</td></tr>
<tr><td>Both Hs move together, bias stable</td><td>sea state: no action</td></tr>
<tr><td>Observations stay, those with WW3 drop</td>
<td>WW3 colocation missing: rerun it, then the L2F</td></tr>
</table></div>
</div>"""
    return section, "\n".join(scripts)
