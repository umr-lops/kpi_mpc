API reference
=============

Configuration
-------------

.. automodule:: kpimpc.config
   :members:

KPI-1b (NRCS)
-------------

.. autofunction:: kpimpc.kpi_WV_nrcs.compute_kpi_1b.compute_kpi_1b

KPI-1d (Hs)
-----------

.. autofunction:: kpimpc.kpi_WV_hs.compute_kpi_1d_v8.compute_kpi_1d

Push to the ECE
---------------

.. automodule:: kpimpc.ece_push
   :members: list_input_files, ece_filename, sftp_command, sftp_batch,
      push_files, check_connection, entrypoint

KPI-1d monitoring figure
------------------------

.. automodule:: kpimpc.kpiplot
   :members: read_kpi_outputs, rolling_trend, make_figure, make_web_page,
      get_parser, entrypoint

.. autodata:: kpimpc.kpiplot.DEFAULT_VISIBLE_SERIES

KPI-1d data diagnostic
----------------------

.. automodule:: kpimpc.kpidiag
   :members: load_records, read_l2f_day, flag_records, daily_table,
      find_events, compute_kpi, kpi_without_flagged, series_without_ipf,
      diagnostic_section
