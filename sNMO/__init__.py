"""sNMO — Single Neuron Model Optimizer.

Fits biophysical neuron models to whole-cell patch-clamp recordings by
wrapping Brian2 simulations with multi-backend optimization.
"""
__version__ = "0.5"

import warnings as _warnings

# Brian2 2.9 calls pyparsing APIs that pyparsing >= 3.3 deprecates; the
# resulting warnings fire on every equation parse and are not actionable here.
try:
    from pyparsing import PyparsingDeprecationWarning as _PyparsingDeprecationWarning
    _warnings.filterwarnings("ignore", category=_PyparsingDeprecationWarning)
except ImportError:  # older pyparsing: no such warnings
    pass

from . import error
from . import optimizer
from . import b2_model
from . import utils

#bring the optimizers to the top level
