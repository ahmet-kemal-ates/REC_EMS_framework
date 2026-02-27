Trainer Package
===============

The Trainer package contains optimization and data-window preparation logic.
It is responsible for turning configuration and datasets into trained decision vectors
used by the hierarchical EMS flow.

This package is where reproducibility and computational tradeoffs are mainly controlled
(population settings, stopping criteria, parallel objective evaluation).

Base Interfaces and Data
------------------------

.. automodule:: Trainer.Trainer
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: Trainer.Dataset.Dataset
   :members:
   :undoc-members:
   :show-inheritance:

GA Optimizer
------------

.. automodule:: Trainer.GA.GA
   :members:
   :undoc-members:
   :show-inheritance:

GA Utilities
------------

.. automodule:: Trainer.GA.utils_funcs.save_results
   :members:
   :undoc-members:

.. automodule:: Trainer.GA.utils_funcs.visualize_GA_results
   :members:
   :undoc-members:
