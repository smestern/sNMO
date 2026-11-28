"""Tools for building and using amortized SBI posteriors over neuron models.

Only :mod:`.posterior` and :mod:`.diagnostics` import torch/sbi; everything
re-exported here works without them.

=============  ==========================================================
Module         Responsibility
=============  ==========================================================
``config``     Default config, deep merge, ``--set`` overrides, model refs
``params``     :class:`ParamSpec`, :class:`ParamSpace`, :func:`resolve_unit`
``validate``   Pre-flight check of constraints against model equations
``stimulus``   :class:`StimulusProtocol`, step / file protocols, alignment
``features``   :class:`SweepBatch`, feature-set registry, observations
``simulator``  :class:`BrianFeatureSimulator`, resumable simulation runs
``posterior``  NPE training and the portable :class:`PosteriorBundle`
=============  ==========================================================
"""
from .params import ParamSpace, ParamSpec, resolve_unit
from .validate import Issue, format_issues, raise_for_issues, validate_constraints
from .stimulus import (AlignedRecording, StimulusProtocol, align_recording_to_protocol, detect_step,
                       load_recording, protocol_from_file, step_protocol)
from .features import (FeatureSet, SweepBatch, compute_observation, get_feature_set, list_feature_sets,
                       register_feature_set)

__all__ = [
    "ParamSpace", "ParamSpec", "resolve_unit",
    "Issue", "validate_constraints", "raise_for_issues", "format_issues",
    "StimulusProtocol", "AlignedRecording", "step_protocol", "protocol_from_file", "load_recording",
    "detect_step", "align_recording_to_protocol",
    "SweepBatch", "FeatureSet", "register_feature_set", "get_feature_set", "list_feature_sets",
    "compute_observation",
]
