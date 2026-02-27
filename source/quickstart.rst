Quickstart
==========

Prerequisites
-------------

* Python 3.10+ recommended.
* Windows PowerShell commands below assume project root (folder with ``main.py``).

Environment Setup
-----------------

.. code-block:: powershell

   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   pip install sphinx

Sanity Run
----------

.. code-block:: powershell

   python .\main.py --num_MGs 2 --data_file .\data\data_ennc_lite_regular_fast.json --simulation offline --approach hier --execution 1 --parallelization no --offline_train_days 14 --save_dir results_lite --dynamic_dir sanity_offline

Open Documentation
------------------

.. code-block:: powershell

   .\make.bat html

Then open:

* ``build/index.html``

Result Folders
--------------

* Offline: ``results_lite/offline/hier/<dynamic_dir>/...``
* Online: ``results_lite/online/hier/<dynamic_dir>/...``
