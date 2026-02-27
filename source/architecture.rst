Architecture
============

System Layers
-------------

1. Configuration layer (JSON scenarios in ``data/``).
2. Simulation layer (Community, MG, ESS, objective functions).
3. Optimization layer (GA-based training and optional benchmark solver).
4. Reporting layer (result persistence and plotting).

Main Runtime Objects
--------------------

``Community``
~~~~~~~~~~~~~

* Loads simulation and economic settings.
* Builds the configured number of MG nodes.
* Exposes shared REC context to objective functions.

``MG``
~~~~~~

* Executes per-timeslot power-flow logic.
* Calls selected ESS backend for charge/discharge updates.
* Computes cost terms and stores trajectories.

``ESS`` Backends
~~~~~~~~~~~~~~~~

* ``ESS_linear``: baseline battery behavior.
* ``ESS_empirical``: ECM-style empirical behavior.
* ``ESS_ennc_lite``: data-driven ESS behavior integrated in the same interface.

``EMS_FIS`` + ``Problem``
~~~~~~~~~~~~~~~~~~~~~~~~~

* ``Problem.hier_of``: hierarchical objective with local-first then REC-level override.
* ``Problem.self_of``: self-consumption baseline objective.
* ``EMS_FIS`` decodes optimized parameters and infers alpha decisions from SoE states.

``GA`` + ``Utility``
~~~~~~~~~~~~~~~~~~~~

* ``GA`` trains decision vectors against objective functions.
* ``Utility`` exports per-run/per-execution summaries and figures.

Data Path
---------

* Raw timeseries source: ``data/raw_data.csv`` loaded by ``Trainer.Dataset.Dataset``.
* Train/test slicing is determined by simulation mode and CLI arguments.
* Result artifacts are stored under ``<save_dir>/<simulation>/<approach>/<dynamic_dir>/...``.
