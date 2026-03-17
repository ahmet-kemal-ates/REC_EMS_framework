Overview
========

Project Context
---------------

Renewable Energy Communities (RECs) require control strategies that are both economically
effective and computationally feasible in realistic operating conditions. This project implements
an online/offline hierarchical Energy Management System (HEMS) for REC microgrids and extends
its battery modeling layer with a data-driven ESS model.

The framework supports:

* REC-level and MG-level cost-aware energy management.
* Hierarchical decision making (local self-consumption + REC orchestrator).
* Multiple ESS backends under a shared interface.
* Reproducible simulation, benchmarking, and report generation.

Project Goals
-------------

The software package is structured to satisfy four technical goals:

1. Integrate a high-fidelity data-driven ESS model in a modular way.
2. Keep computational cost compatible with hierarchical optimization workflows.
3. Preserve compatibility with existing REC HEMS logic and result pipelines.
4. Provide complete documentation, user-facing execution guidance, and API-level references.

What ENNC-lite Means Here
-------------------------

In this repository, ``ennc_lite`` is treated as a **data-driven ESS model** integrated into the REC
HEMS stack. It is selected per microgrid from scenario configuration and evaluated against
baseline ESS formulations under identical operating settings.

Repository Map
--------------

* ``main.py``: simulation orchestration entrypoint.
* ``EMS/``: HEMS logic, community/problem definitions, MG/PV/ESS modules.
* ``Trainer/``: optimization and dataset slicing.
* ``Utility/``: metrics aggregation, JSON export, plotting.
* ``Benchmark/``: numerical baseline optimizer.
* ``scripts/``: case-matrix and report generation utilities.
* ``data/``: scenario JSON files and ESS model assets.
* ``source/``: Sphinx documentation source.
