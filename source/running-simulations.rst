Running Simulations
===================

Main Entry Point
----------------

Use ``main.py`` for all standard runs.

Key CLI Arguments
-----------------

* ``--num_MGs``: number of MG nodes.
* ``--data_file``: scenario/config JSON.
* ``--simulation``: ``offline`` or ``online``.
* ``--approach``: ``hier`` or ``self``.
* ``--execution``: number of executions.
* ``--parallelization``: ``yes`` or ``no`` for GA objective evaluation.
* ``--offline_train_days``: optional offline training-window cap.
* ``--save_dir``: output root directory.
* ``--dynamic_dir``: case-specific folder name.

Reference Run Patterns
----------------------

Offline hierarchical (baseline linear):

.. code-block:: powershell

   python .\main.py --num_MGs 2 --data_file .\data\data_linear_regular_fast.json --simulation offline --approach hier --execution 1 --parallelization no --offline_train_days 14 --save_dir results_lite --dynamic_dir off_np_14_linear

Offline hierarchical (data-driven ENNC-lite):

.. code-block:: powershell

   python .\main.py --num_MGs 2 --data_file .\data\data_ennc_lite_regular_fast.json --simulation offline --approach hier --execution 1 --parallelization no --offline_train_days 14 --save_dir results_lite --dynamic_dir off_np_14_ennc

Online hierarchical (ENNC-lite):

.. code-block:: powershell

   python .\main.py --num_MGs 2 --data_file .\data\data_ennc_lite_online_w14.json --simulation online --approach hier --execution 1 --parallelization yes --save_dir results_lite --dynamic_dir on_p_14_ennc

Self-consumption baseline:

.. code-block:: powershell

   python .\main.py --num_MGs 2 --data_file .\data\data_linear_regular_fast.json --simulation offline --approach self --execution 1 --parallelization no --save_dir results_lite --dynamic_dir self_baseline

Operational Notes
-----------------

* Keep all non-ESS settings fixed for fair model comparisons.
* Use explicit case IDs in ``dynamic_dir`` to simplify report automation.
* For stochastic analyses, set ``--execution`` > 1 and use a deterministic ``Seed`` in JSON.
