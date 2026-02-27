"""Sphinx configuration for REC-EMS + ENNC-lite docs."""

from __future__ import annotations

import os
import sys


# -- Path setup --------------------------------------------------------------

DOCS_SOURCE_DIR = os.path.abspath(os.path.dirname(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(DOCS_SOURCE_DIR, ".."))
sys.path.insert(0, PROJECT_ROOT)


# -- Project information -----------------------------------------------------

project = "REC-EMS + ENNC-lite"
copyright = "2026, CIPAR Labs"
author = "CIPAR Labs"
version = "1.0.0"
release = "1.0.0"


# -- General configuration ---------------------------------------------------

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
]

templates_path = ["_templates"]
exclude_patterns = []
autosummary_generate = True
autodoc_member_order = "bysource"
autodoc_default_options = {
    "members": True,
    "undoc-members": True,
    "show-inheritance": True,
}

# Keep docs buildable even in lean environments without heavy optional deps.
autodoc_mock_imports = [
    "skfuzzy",
    "matplotlib",
    "pandas",
    "scipy",
    "joblib",
]


# -- Options for HTML output -------------------------------------------------

html_theme = "alabaster"
html_title = "REC-EMS + ENNC-lite Documentation"
html_static_path = ["_static"]
