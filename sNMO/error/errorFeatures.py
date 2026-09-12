"""Feature-vector construction for model/data comparison.

Builds the ground-truth feature vector (FI curve, ISIs, resting potential,
subthreshold responses) that optimizers score candidate simulations against.
"""
import numpy as np
from ipfx import feature_extractor
from ..utils.snm_utils import compute_FI_curve, compute_rmp, compute_steady_hyp, compute_min_stim,add_spikes_to_voltage


def model_feature_curve(model):
    """Build the ground-truth feature vector from a model's attached real data.

    Concatenates the FI curve, mean ISIs, resting membrane potential,
    steady-state hyperpolarization, and minimum-voltage deflection of the
    subthreshold sweeps into a single 1-D feature vector.

    Parameters
    ----------
    model : brian2_model
        Model with real data attached (``realX``, ``realY``, ``realC``,
        ``spike_times``, ``subthresholdSweep``); see ``add_real_data()``.

    Returns
    -------
    numpy.ndarray
        1-D concatenated feature vector.
    """
    real_fi, real_isi = compute_FI_curve(model.spike_times, model._run_time) #Compute the real FI curve
    real_fi = np.hstack((real_fi, real_isi))
    real_rmp = compute_rmp(model.realY, model.realC)
    real_min = []
    real_subt = []
    for x in  model.subthresholdSweep :
        temp = compute_steady_hyp(model.realY[x, :].reshape(1,-1), model.realC[x, :].reshape(1,-1))
        temp_min = compute_min_stim(model.realY[x, :], model.realX[x,:], strt=0.62, end=1.2)
        real_subt.append(temp)
        real_min.append(temp_min)
    real_subt = np.array(real_subt)        
    
    real_min = np.hstack(real_min)
    
    np_o = np.hstack((real_fi, real_rmp, real_subt, real_min))
    
    return np_o


class FeatureExtractor():
    """Sweep-level feature extractor (work in progress).

    Intended to extract spike, waveform, and subthreshold features from a
    single sweep for error computation. The private extraction methods are
    currently stubs.
    """

    def __init__(self):
        return self

    def extract_features(self, t, v, i, s, dt, start, end, impute_spikes=False):
        """Extract spike, waveform, and subthreshold features from one sweep.

        Parameters
        ----------
        t : numpy.ndarray
            Time array for the sweep.
        v : numpy.ndarray
            Recorded voltage trace (mV).
        i : numpy.ndarray
            Injected current trace (pA).
        s : numpy.ndarray
            Spike times for the sweep, in seconds.
        dt : float
            Timestep in ms.
        start : float
            Stimulus start time, in seconds.
        end : float
            Stimulus end time, in seconds.
        impute_spikes : bool, optional
            If True, superimpose spikes onto the voltage trace before
            extraction, by default False.

        Returns
        -------
        dict
            Mapping of feature names to values.
        """
        features = {}

        if impute_spikes:
            s = add_spikes_to_voltage(t, v, s, dt)

        # extract spike features
        spike_features = self._extract_spike_features(t, v, i, s, dt, start, end)
        features.update(spike_features)

        # extract waveform features
        waveform_features = self._extract_waveform_features(t, v, i, s, dt, start, end)
        features.update(waveform_features)

        # extract subthresh features
        subthresh_features = self._extract_subthresh_features(t, v, i, s, dt, start, end)
        features.update(subthresh_features)

        return features
    
    def _extract_spike_features(self, t, v, i, s, dt, start, end):
        pass