"""Project-wide pytest configuration.

Inserts the project root and the exp/ directory into sys.path so that test
modules can import both ``src.*`` / ``loaders.*`` packages and the standalone
``exp_*.py`` scripts without any in-test path manipulation.
"""

import sys
import os

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# Allow ``import src.metrics``, ``import loaders.load_data``, etc.
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# Allow ``from exp_1_replication import run_all_experiments``, etc.
_EXP_DIR = os.path.join(_PROJECT_ROOT, "exp")
if _EXP_DIR not in sys.path:
    sys.path.insert(0, _EXP_DIR)
