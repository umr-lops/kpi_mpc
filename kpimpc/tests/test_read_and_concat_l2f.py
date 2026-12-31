"""All the L2F files of a day are read, each acquisition once."""

import datetime

import numpy as np
import pytest
import xarray as xr

from kpimpc.kpi_WV_hs.read_and_concat_L2F import (
    ipf_rank,
    read_L2F_with_xarray,
    select_L2F_files,
)

DAY = datetime.datetime(2026, 10, 21)


def l2f_name(day, ipf, sat="S1C"):
    return f"{sat}_WV_L2F_enriched_LOPS_{day:%Y%m%d}_daily_IPF_{ipf}.nc"


def write_l2f(root, day, ipf, hours, value):
    """L2F file with one acquisition per hour of *hours*, Hs = *value*."""
    directory = root / day.strftime("%Y") / day.strftime("%j")
    directory.mkdir(parents=True, exist_ok=True)
    times = np.datetime64(day, "s") + np.array(hours) * np.timedelta64(
        3600, "s"
    )
    n = len(hours)
    xr.Dataset(
        {
            "s1_effective_hs_2Dcutoff": ("fdatedt", np.full(n, value)),
            "ecmwf0125_uwind": ("fdatedt", np.full(n, 3.0)),
            "ecmwf0125_vwind": ("fdatedt", np.full(n, 4.0)),
            "pair": (("fdatedt", "dataset"), np.full((n, 2), value)),
        },
        coords={"fdatedt": times.astype("datetime64[ns]")},
    ).to_netcdf(directory / l2f_name(day, ipf), engine="h5netcdf")


def read(root, start, stop, **kwargs):
    return read_L2F_with_xarray(
        start,
        stop,
        satellites=["S1C"],
        variables=[
            "s1_effective_hs_2Dcutoff",
            "ecmwf0125_uwind",
            "ecmwf0125_vwind",
            "pair",
        ],
        alternative_L2F_path=str(root),
        **kwargs,
    )["S1C"]


@pytest.mark.parametrize(
    "ipf, rank",
    [("004.03", 4.03), ("004.11", 4.11), ("_03.52", 3.52), ("unknown", -1)],
)
def test_ipf_rank(ipf, rank):
    assert ipf_rank("/l2f/" + l2f_name(DAY, ipf)) == pytest.approx(rank)


def test_select_files_period_and_order():
    next_day = DAY + datetime.timedelta(days=1)
    names = [
        l2f_name(next_day, "004.03"),
        l2f_name(DAY, "unknown"),
        l2f_name(DAY, "004.03"),
        l2f_name(DAY, "004.11"),
        l2f_name(DAY - datetime.timedelta(days=1), "004.03"),
    ]
    assert select_L2F_files(names, DAY, next_day) == [
        names[3],
        names[2],
        names[1],
        names[0],
    ]


def test_interleaved_versions_are_all_read(tmp_path):
    write_l2f(tmp_path, DAY, "004.03", [0, 2, 10], 1.0)
    write_l2f(tmp_path, DAY, "004.11", [1, 5], 2.0)
    ds = read(tmp_path, DAY, DAY)
    hours = (ds["fdatedt"].values - np.datetime64(DAY)) / np.timedelta64(
        1, "h"
    )
    assert hours.tolist() == [0, 1, 2, 5, 10]
    assert ds["s1_effective_hs_2Dcutoff"].values.tolist() == [1, 2, 1, 2, 1]
    assert ds["pair"].values[:, 1].tolist() == [1, 2, 1, 2, 1]
    assert ds["ecmwf_wind_speed"].values.tolist() == [5] * 5


def test_duplicates_keep_the_most_recent_version(tmp_path):
    write_l2f(tmp_path, DAY, "004.02", [0, 1, 2], 1.0)
    write_l2f(tmp_path, DAY, "004.03", [1], 2.0)
    write_l2f(tmp_path, DAY, "unknown", [2, 3], 3.0)
    ds = read(tmp_path, DAY, DAY)
    assert ds["s1_effective_hs_2Dcutoff"].values.tolist() == [1, 2, 1, 3]


def test_one_file_per_day(tmp_path):
    next_day = DAY + datetime.timedelta(days=1)
    write_l2f(tmp_path, DAY, "004.03", [3, 1], 1.0)
    write_l2f(tmp_path, next_day, "004.03", [0], 2.0)
    ds = read(tmp_path, DAY, next_day)
    assert ds["s1_effective_hs_2Dcutoff"].values.tolist() == [1, 1, 2]
    assert ds.indexes["fdatedt"].is_monotonic_increasing
