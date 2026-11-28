"""Shared pytest setup: numpy codegen for Brian2 (no Cython compiles) and a headless matplotlib."""
import os
import warnings

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import brian2  # noqa: E402

brian2.prefs.codegen.target = "numpy"

# pyparsing 3.3 deprecations raised from inside Brian2's equation parser
warnings.filterwarnings("ignore", message=r".*deprecated.*", module=r"pyparsing.*")
warnings.filterwarnings("ignore", message=r".*deprecated - use.*")


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: trains a small posterior (tens of seconds)")
