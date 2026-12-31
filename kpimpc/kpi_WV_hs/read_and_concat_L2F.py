# encoding -utf8-
"""
read and concatenate daily files variables into a xarray Datatset
"""
import datetime
import glob
import logging
import os
import time

import numpy as np
import xarray

from kpimpc.config import DIR_L2F_WV_DAILY, SAR_UNITS


def preprocess_L2F(ds, variables=None, add_ecmwf_wind=True):
    """

    :param ds:
    :param variables:
    :return:
    """
    # filee = ds.encoding["source"]
    # logging.info(os.path.basename(filee))
    ds = ds.sortby("fdatedt")
    if variables is not None:
        ds = ds[variables]
        for kk in ds.keys():
            logging.debug("test kk : %s", kk)
            if "dataset" in ds[kk].dims:
                logging.debug("split %s in S1 + WW3 vars")
                ds[kk + "_ww3"] = xarray.DataArray(
                    ds[kk][:, 1].values, dims=["fdatedt"]
                )  # checked in partition_wv_xassignement.py
                ds[kk + "_s1"] = xarray.DataArray(
                    ds[kk][:, 0].values, dims=["fdatedt"]
                )
    if "ecmwf_wind_speed" not in ds and add_ecmwf_wind:
        tmpval = np.sqrt(
            ds["ecmwf0125_uwind"].values ** 2.0
            + ds["ecmwf0125_vwind"].values ** 2.0
        )
        ds["ecmwf_wind_speed"] = xarray.DataArray(tmpval, dims=["fdatedt"])
    if "pol" in ds:
        ds["pol"] = ds["pol"].astype(str)
    #     #logging.info('pol dtype %s',ds['pol'].dtype)
    # # if 'class_1' in ds:
    # #     logging.info('class_1 dtype %s',ds['class_1'].dtype)
    # #     logging.info('class_1 val %s',ds['class_1'].values)
    # #     ds['class_1'] = ds['class_1'].astype(str)
    # for vv in ds:
    #     if ds[vv].dtype!='float32':
    #         logging.info('%s %s is %s',os.path.basename(filee),vv,ds[vv].dtype)
    # #     if ds[vv].dtype=='byte':
    # #         logging.info('%s is byte')
    # #     elif ds[vv].dtype=='str':
    # #         logging.info('%s is str')
    # #     logging.info('vv : %s dtype %s',vv,ds[vv].dtype)
    # #for dd in ds.dims:
    #    if 'dataset' in ds.dims:
    ds = ds.assign_coords(
        {"dataset": ["sar", "ww3"]}
    )  # to fix a S1B 20210223 file...
    # logging.info('ds.dims  %s ',ds.dims)
    # logging.info('ds %s',ds)
    return ds


def ipf_rank(path):
    """Sort key of a daily L2F file by IPF version, from its file name.

    ``..._daily_IPF_004.03.nc`` gives ``4.03``; -1 when the version is not a
    number (e.g. ``unknown``), so that such a file never has priority.

    :param path: str
    :return: float
    """
    name = os.path.basename(path)
    version = name.rsplit("IPF_", 1)[-1].removesuffix(".nc").strip("_")
    try:
        return float(version)
    except ValueError:
        return -1.0


def select_L2F_files(paths, start, stop):
    """Daily L2F files between *start* and *stop* (inclusive).

    A day has one file per IPF version: all of them are kept, the most recent
    version first.

    :param paths: list of str
    :param start: datetime.datetime
    :param stop: datetime.datetime
    :return: list of str sorted by day, then by decreasing IPF version
    """
    dated = []
    for path in paths:
        day = datetime.datetime.strptime(
            os.path.basename(path).split("_")[5], "%Y%m%d"
        )
        if start <= day <= stop:
            dated.append((day, -ipf_rank(path), path))
    return [path for _, _, path in sorted(dated)]


def sort_and_drop_duplicates(ds):
    """Sort by time and keep each acquisition once.

    The files of two IPF versions of the same day are interleaved in time, and
    an acquisition processed with both versions is in both files. The first
    occurrence along ``fdatedt`` is kept: the most recent IPF version when the
    files come from :func:`select_L2F_files`.

    :param ds: xarray.Dataset
    :return: xarray.Dataset
    """
    _, first = np.unique(ds["fdatedt"].values, return_index=True)
    nb_duplicates = ds.sizes["fdatedt"] - len(first)
    if nb_duplicates:
        logging.info("nb acquisitions in several files: %s", nb_duplicates)
    return ds.isel(fdatedt=first)


def read_L2F_with_xarray(
    start,
    stop,
    satellites=SAR_UNITS,
    variables=None,
    alternative_L2F_path=None,
    add_ecmwf_wind=True,
    developer_mode=False,
):
    """

    :param start: datetime.date or datetime.datetime
    :param stop: datetime.date or datetime.datetime
    :param satellites: list of str e.g. ['S1A','S1B']
    :param variables: list of str or None
    :param alternative_L2F_path: str or None path to alternative L2F directory
    :param add_ecmwf_wind :bool True -> add ecmwf wind speed variable
    :param developer_mode: bool True -> reduce number of files read for fast test

    :return:
        ds_dict_sat: dict of xarray.Dataset keyed by satellite name
    """
    if isinstance(start, datetime.date):
        start = datetime.datetime(start.year, start.month, start.day)
    if isinstance(stop, datetime.date):
        stop = datetime.datetime(stop.year, stop.month, stop.day)
    logging.info("Sentinel-1 L2F lecture between %s and %s", start, stop)
    ds_dict_sat = {}
    for satr in satellites:
        ds_dict_sat[satr] = {}
    for (
        sensor
    ) in (
        satellites
    ):  # pas de S1B pour le moment car pas de fichier avec les varaibles cross assigned 28 janvier 2020
        if alternative_L2F_path is None:
            datadir = DIR_L2F_WV_DAILY
        else:
            datadir = alternative_L2F_path
        if start.year == stop.year:
            pat = os.path.join(
                datadir, start.strftime("%Y"), "*", sensor + "*nc"
            )
        else:
            pat = os.path.join(datadir, "*", "*", sensor + "*nc")
        logging.info("pattern to search for L2F =%s", pat)
        listnc0 = glob.glob(pat)
        listnc = select_L2F_files(listnc0, start, stop)
        if developer_mode:
            logging.info("developer_mode ON: last 3 files only")
            listnc = listnc[-3:]
        logging.info("nb files found without date filter = %s", len(listnc0))
        logging.info("nb files found with date filter = %s", len(listnc))
        for kk in listnc:
            logging.debug(kk)
        if len(listnc) > 0:
            t0 = time.time()
            # logging.info('nested')
            tmpds = xarray.open_mfdataset(
                listnc,
                preprocess=lambda ds: preprocess_L2F(
                    ds, variables, add_ecmwf_wind
                ),
                engine="h5netcdf",
                combine="nested",
                concat_dim="fdatedt",
            )
            ds_dict_sat[sensor] = sort_and_drop_duplicates(tmpds)
            logging.info(
                "elapsed time to read L2F %s files : %1.1f seconds",
                len(listnc),
                time.time() - t0,
            )
        else:
            logging.warning(
                "no L2F files found for satellite %s between %s and %s",
                sensor,
                start,
                stop,
            )

    return ds_dict_sat


if __name__ == "__main__":
    root = logging.getLogger()
    if root.handlers:
        for handler in root.handlers:
            root.removeHandler(handler)
    import argparse

    parser = argparse.ArgumentParser(description="read and concat")
    parser.add_argument("--verbose", action="store_true", default=False)
    args = parser.parse_args()
    fmt = "%(asctime)s %(levelname)s %(filename)s(%(lineno)d) %(message)s"
    if args.verbose:
        logging.basicConfig(
            level=logging.DEBUG, format=fmt, datefmt="%d/%m/%Y %H:%M:%S"
        )
    else:
        logging.basicConfig(
            level=logging.INFO, format=fmt, datefmt="%d/%m/%Y %H:%M:%S"
        )
    start = datetime.datetime(2021, 7, 1)
    stop = datetime.datetime(2021, 8, 2)
    start = datetime.datetime(2021, 7, 24)
    stop = datetime.datetime(2021, 8, 9)
    print("start", start)
    logging.info("%s %s", start, stop)
    test_vars = [
        "oswWindSpeed",
        "oswLon",
        "oswLat",
        "fdatedt",
        "oswHeading",
        "wind_speed_model",
        "azimuth_angle",
        "wind_speed_model_u",
        "wind_speed_model_v",
        "ecmwf0125_uwind",
        "ecmwf0125_vwind",
        "rvlNrcsGridmean",
        "class_1",
    ]
    test_vars = None
    sat = SAR_UNITS
    ds_sat = read_L2F_with_xarray(
        start,
        stop,
        satellites=sat,
        variables=None,
        alternative_L2F_path=None,
        add_ecmwf_wind=True,
    )
    logging.info(ds_sat.keys())
    logging.info("var = %s", ds_sat[sat[0]].keys())
    logging.info("nb dates : %s", len(ds_sat[sat[0]]["fdatedt"]))
    logging.info("over")
    print("over")
