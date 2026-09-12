"""sNMO — Single Neuron Model Optimizer.

Fits biophysical neuron models to whole-cell patch-clamp recordings by
wrapping Brian2 simulations with multi-backend optimization.
"""
__version__ = "0.5"

from . import error
from . import optimizer
from . import b2_model
from . import utils

#bring the optimizers to the top level
