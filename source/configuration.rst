Configuration Reference
=======================

Scenario JSON files in ``data/`` are the single source of truth for experiments.

Top-Level Sections
------------------

``global``
~~~~~~~~~~

Execution defaults:

* ``EMS``: currently ``FIS``.
* ``Trainer``: currently ``GA``.
* ``Approach``: ``hier`` or ``self``.
* ``Parallelization``: ``yes`` or ``no``.
* ``Simulation``: ``offline`` or ``online``.
* ``Online window``: rolling window size (days) for online mode.
* ``Executions``: repeated stochastic runs.
* ``Seed``: reproducibility control.

``simulation``
~~~~~~~~~~~~~~

* ``delta_t``: timestep in minutes.

``economic_params``
~~~~~~~~~~~~~~~~~~~

Tariff and cost terms used in MG-level accounting (purchase cost, shared-energy revenues,
PV operating terms, VAT, fixed bill costs).

``architecture``
~~~~~~~~~~~~~~~~

Defines each microgrid (``mg0``, ``mg1``, ...):

* ``pv_plant`` settings.
* ``ESS`` settings including model selection.

ESS model selection:

* ``linear``
* ``empirical``
* ``ennc_lite``

For ``ennc_lite`` include at least:

* ``ennc_lite_model`` path
* base ESS fields (Q, P_S_max, eta, SoE limits, etc.)

Optional ENNC-lite controls:

* ``temp_c``
* ``min_voltage_v``
* ``max_voltage_v``
* ``fallback_to_nominal_voltage``

``optimization_params``
~~~~~~~~~~~~~~~~~~~~~~~

GA configuration:

* ``gene_lims``: lower/upper bounds per decision gene.
* ``meta_params``: population, mutation/crossover, and stopping criteria.

``fuzzy_params``
~~~~~~~~~~~~~~~~

FIS template decoded by GA individuals:

* input/output membership function families,
* rule list,
* initial abscissas and inference settings.

Recommended Config Sets
-----------------------

Offline comparisons:

* ``data/data_linear_regular_fast.json``
* ``data/data_ennc_lite_regular_fast.json``

Online comparisons:

* ``data/data_linear_online_w14.json``
* ``data/data_linear_online_w28.json``
* ``data/data_ennc_lite_online_w14.json``
* ``data/data_ennc_lite_online_w28.json``

ENNC-lite assets:

* ``data/ennc_lite_model.json``
* ``data/ennc_lite_model_online.json``
