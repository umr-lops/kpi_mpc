Command-line usage
==================

Each KPI command processes one unit, one WV incidence angle and one end date,
and writes one text file
``<outputdir>/<version>/kpi_output_<sat>_<wv>_<YYYYMMDD>.txt``. An existing
output is kept unless ``--overwrite`` is given.

The output line holds the KPI (%), the start and stop of the analysed period,
the envelope, the number of measurements, the mean bias and the standard
deviation of the difference.

Example on the Ifremer HPC::

    export KPIMPC_DATA_ROOT=/legacy/project/cersat/public
    kpinrcs --satellite S1C --wv wv1 --enddate 20261120 --outputdir /tmp/kpi_1b
    kpihs --satellite S1D --wv wv2 --enddate 20261120 --outputdir /tmp/kpi_1d
    kpipush --kpi kpi1d --startdate 20261120 --stopdate 20261125 --dry-run

kpinrcs (KPI-1b)
----------------

Reads the aggregated WV SLC calibration file of the unit
(:data:`kpimpc.config.INPUT_files`). Output version directory:
``v2percentile95``.

.. argparse::
   :module: kpimpc.kpi_WV_nrcs.compute_kpi_1b
   :func: get_parser
   :prog: kpinrcs

kpihs (KPI-1d)
--------------

Reads the WV L2F daily files (:data:`kpimpc.config.DIR_L2F_WV_DAILY`) of the
analysed month and of the 3 months before. Output version directory:
``v8percentile95``.

A day can have several L2F files, one per IPF version: all of them are read,
and an acquisition processed with several versions is used once, in the most
recent one.

.. argparse::
   :module: kpimpc.kpi_WV_hs.compute_kpi_1d_v8
   :func: get_parser
   :prog: kpihs

kpipush (input files to the ECE)
--------------------------------

See :doc:`operations` for the file naming and the network requirements.

.. argparse::
   :module: kpimpc.ece_push
   :func: get_parser
   :prog: kpipush

kpiplot (KPI-1d monitoring figure and web page)
-----------------------------------------------

Reads all the ``kpi_output_*.txt`` files of the ``kpihs`` output directory
and writes into the web directory:

- the static 5-panel PNG figure (KPI, KPI zoom, envelop, number of
  colocations, bias as a function of the start date of the analysed
  period), and
- an ``index.html`` page with a **diagnostic of the input data** over the
  last 60 days (see below), the static figure, one **interactive**
  figure per panel (Plotly, self-contained: drag to zoom, hover of every
  point at the native daily resolution, legend toggling) displayed in
  tabs, and a table of the latest values per series.

Each long-term figure overlays a bold **rolling median** per series
(``--trend-window-days``).  Requires the ``plot`` extra (``matplotlib`` +
``plotly``).

The data diagnostic reads the daily WV L2F files (``--diag-l2f-dir``,
``--diag-days``, ``--workers``) with the filters of ``kpihs``:

- a status per unit / WV, with the KPI recomputed **without the flagged
  days**: an anomaly inflates the envelope of the following months and hides
  a KPI below its target;
- the events (bias shift and the side that moved, missing WW3, low coverage,
  missing files) over all the data used by the latest KPI, linked to the
  known ESA disclaimers (``kpimpc.kpidiag.KNOWN_EVENTS``);
- daily curves (bias, share inside the envelope, SAR and WW3 Hs, NRCS,
  azimuth cut-off, number of observations), also written to
  ``kpi1d_daily_diagnostic.csv``.

A button shows the long-term KPI **with or without the IPF 004.11 data**
(October 2026, degraded swell).  "With" is the default and matches the
``kpihs`` outputs, which are not modified.  The values without these data are
in ``kpi1d_without_ipf_004.11.csv``, which also serves as a cache: only the
KPIs of the last 25 days are computed again.

.. argparse::
   :module: kpimpc.kpiplot
   :func: get_parser
   :prog: kpiplot
