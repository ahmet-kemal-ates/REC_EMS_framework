Comparison Protocol
===================

Objective
---------

Produce technically fair ESS model comparisons in the REC HEMS framework.

Controlled Variables
--------------------

Keep fixed across compared runs:

* number of MGs,
* simulation mode,
* approach,
* window size,
* parallelization setting,
* seed policy,
* execution count.

Variable Under Test
-------------------

Change only ESS model selection:

* ``linear`` vs ``ennc_lite``.

Recommended Case Matrix
-----------------------

* Offline, no parallel: 14d and 28d windows.
* Online, no parallel: 14d and 28d windows.
* Offline, parallel: 14d and 28d windows.
* Online, parallel: 14d and 28d windows.

Reporting Pipeline
------------------

1. Execute paired runs for each case ID.
2. Generate merged case report:

.. code-block:: powershell

   python .\scripts\generate_case_matrix_report.py --project_dir . --out_dir results_lite/benchmarks/case_matrix_report --cases all

3. Optionally collect runtime and seed-sweep summaries.

Interpretation Guideline
------------------------

* Positive gain for ENNC-lite means lower cost than linear under the same case settings.
* Evaluate both absolute cost deltas and percentage gains.
* Use runtime reports to assess practicality alongside economic performance.
