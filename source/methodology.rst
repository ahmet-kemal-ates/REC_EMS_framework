Methodology
===========

Design Principles
-----------------

The implementation follows a modular architecture so model innovation and EMS logic can evolve
without breaking execution flows.

Core principles:

* Interface consistency for ESS variants.
* Separation of optimization, simulation, and reporting responsibilities.
* Configuration-driven experiments from JSON files.
* Reproducible runs via fixed seeds and explicit case naming.

Model Integration Workflow
--------------------------

1. Define ESS parameters in ``architecture.mgX.ESS``.
2. Select ESS backend by ``model`` (``linear``, ``empirical``, ``ennc_lite``).
3. Instantiate MG nodes through ``Community``.
4. Execute objective functions through ``Problem``.
5. Run optimization and save artifacts through ``Trainer`` + ``Utility``.

Simulation Strategy
-------------------

Offline strategy:

* Train hierarchical controller on historical data window.
* Test on final-day slice.
* Optionally limit training window with ``--offline_train_days``.

Online strategy:

* Roll forward one timeslot at a time.
* Retrain in a moving historical window.
* Preserve MG internal state between timeslots.

Evaluation Strategy
-------------------

Recommended evaluation compares ESS models under controlled conditions:

* Keep ``num_MGs``, seeds, windows, and execution count fixed.
* Change only ESS model choice.
* Compare community-level and MG-level metrics.
* Summarize with generated benchmark scripts.
