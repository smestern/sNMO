"""Shared pytest setup: numpy codegen for Brian2 (no Cython compiles) and a headless matplotlib.

Warning filters live in pyproject.toml ([tool.pytest.ini_options]).
"""
import os

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import brian2  # noqa: E402

brian2.prefs.codegen.target = "numpy"


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: trains a small posterior (tens of seconds)")
