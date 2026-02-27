Outputs and Artifacts
=====================

Output Layout
-------------

All run outputs are organized by simulation, approach, and case tag:

* ``<save_dir>/offline/<approach>/<dynamic_dir>/...``
* ``<save_dir>/online/<approach>/<dynamic_dir>/...``

Typical Artifacts
-----------------

* ``training/results_exec_<n>/results.json``
* ``test/results_exec_<n>/results.json``
* ``test/results_exs/results.json`` (execution aggregates)
* ``fis/fis.json``
* ``fis/figures/*.png``
* ``<phase>/figures/MG_<i>/*.png``

Result Schema Highlights
------------------------

Execution-level ``results.json`` includes:

* ``community``: total and normalized cost metrics.
* ``best_ind``: optimized vector for hierarchical runs.
* ``mg_<i>``: trajectories and decomposed cost terms per MG.

Benchmark/Report Outputs
------------------------

Case-matrix reporting produces:

* ``comparison_summary.csv``
* ``comparison_summary.json``
* ``comparison_report.md``
* plot files (grouped costs, gains, monthly comparison, heatmap when applicable)

Reproducibility Practices
-------------------------

* Use fixed seeds where deterministic replay is required.
* Preserve the config file and CLI command used for each case.
* Archive compact report folders for sharing; keep full raw traces locally when large.
