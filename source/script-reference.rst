Script Reference
================

The ``scripts/`` directory contains automation tools for reproducible analysis and reporting.

Primary Reporting Scripts
-------------------------

``generate_case_matrix_report.py``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Creates comparison CSV/JSON/Markdown plus summary figures for selected case IDs.

.. code-block:: powershell

   python .\scripts\generate_case_matrix_report.py --project_dir . --out_dir results_lite/benchmarks/case_matrix_report --cases all

``collect_case_runtimes.py``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Runs selected scenarios and records runtime-focused artifacts.

``summarize_seed_subset.py``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Aggregates selected multi-seed results.

``generate_selected_trajectories.py``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Produces trajectory plots for chosen cases and MG variables.

``summarize_ess_behavior.py``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Extracts ESS-level behavior summaries from run artifacts.

Additional Utilities
--------------------

* ``benchmark_matrix.py``
* ``benchmark_report.py``
* ``online_requirement_sweep.py``
* ``seed_sweep_compare.py``
* ``build_ennc_lite_from_data.py``

Usage Guidance
--------------

* Run scripts from repository root.
* Keep consistent ``dynamic_dir`` naming for robust post-processing.
* Store generated summaries under ``results_lite/benchmarks/``.
