EMS Package
===========

The EMS package defines the simulation domain: REC community composition, MG behavior,
ESS model interfaces/backends, and objective functions used by optimizers.

In the end-to-end flow, these modules are the core runtime model that ``main.py``
builds and evaluates.

EMS Core
--------

.. automodule:: EMS.EMS
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: EMS.EMS_FIS
   :members:
   :undoc-members:
   :show-inheritance:

Problem and Community
---------------------

These modules connect the high-level strategy (``hier`` or ``self``) with
concrete REC structure and objective evaluation.

.. automodule:: EMS.Problem.Problem
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: EMS.Community.Community
   :members:
   :undoc-members:
   :show-inheritance:

Microgrid and Assets
--------------------

These modules implement per-node dynamics, including PV behavior and ESS variants
(``linear``, ``empirical``, and the data-driven ``ennc_lite`` backend).

.. automodule:: EMS.Community.MG.MG
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: EMS.Community.MG.PV.PV
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: EMS.Community.MG.ESS.ESS
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: EMS.Community.MG.ESS.ESS_linear
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: EMS.Community.MG.ESS.ESS_empirical
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: EMS.Community.MG.ESS.ESS_ennc_lite
   :members:
   :undoc-members:
   :show-inheritance:
