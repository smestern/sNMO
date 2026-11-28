"""sNMO — Single Neuron Model Optimizer.

Fits biophysical neuron models to whole-cell patch-clamp recordings by
wrapping Brian2 simulations with multi-backend optimization.
"""
__version__ = "0.5"

import warnings as _warnings


def _ignore_pyparsing_deprecations():
    """Brian2 2.9 calls pyparsing APIs that pyparsing >= 3.3 deprecates; the
    resulting warnings fire on every equation parse and are not actionable here.

    Filters are first-match, and importing torch/sbi prepends a ``once``
    filter for ``UserWarning`` (a base class of these warnings), so this is
    applied again after those imports.
    """
    try:
        from pyparsing import PyparsingDeprecationWarning
    except ImportError:  # older pyparsing: no such warnings
        return
    _warnings.filterwarnings("ignore", category=PyparsingDeprecationWarning)


_ignore_pyparsing_deprecations()
from . import error  # noqa: E402
from . import optimizer  # noqa: E402
_ignore_pyparsing_deprecations()
from . import b2_model  # noqa: E402
from . import utils  # noqa: E402

#bring the optimizers to the top level
