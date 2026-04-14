"""Standalone objective / error functions for single-neuron fitting.

Each function takes a ``brian2_model`` instance (or compatible object) plus a
``param_dict``, runs the necessary simulations, and returns error arrays.

These replace the old methods that were baked into ``brian2_model``. They can
be used directly in an optimiser loop or as building blocks for custom
objective functions.

All functions are designed to work with *any* model, not just adEx. They rely
solely on the model's ``run_sim`` / ``get_output_trace`` API and the
data attributes (``realX``, ``realY``, ``realC``, ``spike_times``, etc.).
"""

import numpy as np
from brian2 import second, ms

# ---------------------------------------------------------------------------
# Utility imports — import from specific submodules to avoid __init__ issues
# ---------------------------------------------------------------------------
from ..utils.snm_utils import (
    compute_mse,
    compute_mlse,
    compute_spike_dist,
    compute_spike_dist_euc,
    compute_min_stim,
    find_stim_changes,
    compute_FI_curve,
    compute_steady_hyp,
    compute_rmp,
)
from ..error.spikeTrainErrors import emd_isi


# ---------------------------------------------------------------------------
# Local helpers (previously missing from utils)
# ---------------------------------------------------------------------------

def _compute_emd_1d(hist1, hist2):
    """1-D earth mover's distance between two histograms (same bin count)."""
    cdf1 = np.cumsum(hist1)
    cdf2 = np.cumsum(hist2)
    return np.sum(np.abs(cdf1 - cdf2))


def _compute_sweepwise_isi_hist(spike_times, run_time, bins):
    """Per-sweep ISI histogram."""
    hists = []
    for st in spike_times:
        if len(st) > 1:
            isi = np.diff(np.asarray(st)) * 1000  # s → ms
            hists.append(np.histogram(isi, bins=bins)[0])
        else:
            hists.append(np.zeros(len(bins) - 1))
    return np.vstack(hists)


# ===================================================================
# Objective functions
# ===================================================================

def spike_distance(model, param_dict):
    """Per-unit spike distance error over spiking sweeps.

    Replaces the old ``brian2_model.opt_spikes``.
    """
    model.set_params(param_dict)
    error_s = np.zeros(model.N)

    for sweep in np.asarray(model.spikeSweep):
        spikes, _ = model.run_sim(sweepNumber=int(sweep))
        temp_spike_array = spikes.spike_trains()
        sweep_error_s = []
        for unit in np.arange(model.N):
            temp = temp_spike_array[unit] / second
            if len(temp) < 1:
                temp_dist = 99999
            else:
                try:
                    temp_dist = compute_spike_dist_euc(
                        np.hstack((np.log10(temp[0] * 1000), np.diff(temp) * 1000)),
                        np.hstack((np.log10(model.spike_times[int(sweep)][0] * 1000),
                                   np.diff(model.spike_times[int(sweep)]) * 1000)),
                    )
                except Exception:
                    temp_dist = 99
            sweep_error_s = np.hstack((sweep_error_s, temp_dist))
        error_s = np.vstack((error_s, sweep_error_s))

    error_s = np.sum(error_s, axis=0)
    return np.nan_to_num(error_s, nan=999)


def trace_mse(model, param_dict, during_stim=True):
    """Per-unit trace MSE over subthreshold sweeps.

    Replaces the old ``brian2_model.opt_trace``.
    """
    model.set_params(param_dict)
    error_t = np.zeros(model.N)

    for sweep in np.asarray(model.subthresholdSweep):
        stim_t = find_stim_changes(model.realC[0, :])
        _, traces = model.run_sim(sweepNumber=int(sweep))
        sim_output = model.get_output_trace(traces, neuron_idx=None)  # shape (N, T)
        if during_stim:
            sweep_error_t = np.apply_along_axis(
                compute_mse, 1,
                sim_output[:, stim_t[0]:stim_t[1]],
                model.realY[int(sweep), stim_t[0]:stim_t[1]],
            )
        else:
            sweep_error_t = np.apply_along_axis(
                compute_mse, 1,
                sim_output,
                model.realY[int(sweep), :],
            )
        error_t = error_t + sweep_error_t

    error_t /= len(model.subthresholdSweep)
    return np.nan_to_num(error_t, nan=9999, posinf=9999, neginf=9999)


def combined_error(model, param_dict):
    """Multi-objective error combining trace MSE, spike distance, FI and ISI errors.

    Replaces the old ``brian2_model.opt_full_mse``.

    Returns
    -------
    tuple : (mean_error, error_t, error_fi, error_isi, error_s)
    """
    model.set_params(param_dict)

    spikes_full = []
    isi_full = []
    spiking_vm = []
    error_t = np.zeros(model.N)
    error_s = np.zeros(model.N)
    neuronwise_isi_full = [[] for _ in range(model.N)]

    for sweep in np.arange(model.realX.shape[0]):
        spikes, traces = model.run_sim(sweepNumber=int(sweep))
        temp_spike_array = spikes.spike_trains()
        sim_output = model.get_output_trace(traces, neuron_idx=None)

        neuron_wise_spikes = []
        neuron_wise_isi = []
        neuron_wise_spiking_vm = [np.mean(sim_output, axis=1)]
        spiking_vm.append(neuron_wise_spiking_vm)
        sweep_error_s = []

        for p in np.arange(model.N):
            pspikes = temp_spike_array[p]
            if len(pspikes) > 0:
                neuron_wise_spikes.append(len(pspikes))
                spike_s = pspikes / ms
                if len(spike_s) > 1:
                    neuronwise_isi_full[p].append(np.diff(spike_s))
                    neuron_wise_isi.append(
                        emd_isi(
                            np.append(np.diff(spike_s), 1),
                            np.append(np.diff(model.spike_times[int(sweep)] * 1000), 1),
                        )
                    )
                else:
                    neuron_wise_isi.append(
                        emd_isi(
                            np.append([0], 1),
                            np.append(np.diff(model.spike_times[int(sweep)] * 1000), 1),
                        )
                    )
                if int(sweep) in model.spikeSweep:
                    if len(spike_s) < 1:
                        temp_dist = np.nan
                    else:
                        try:
                            temp_dist = compute_spike_dist(spike_s / 1000, model.spike_times[int(sweep)])
                        except Exception:
                            temp_dist = 99999
                    sweep_error_s.append(temp_dist)
            else:
                sweep_error_s.append(np.nan)
                neuron_wise_spikes.append(0)
                neuron_wise_isi.append(
                    emd_isi(
                        np.append([0], 1),
                        np.append(np.diff(model.spike_times[int(sweep)] * 1000), 1),
                    )
                )

        isi_full.append(np.nan_to_num(np.hstack(neuron_wise_isi)))
        spikes_full.append(np.hstack(neuron_wise_spikes))

        # Subthreshold trace error
        if int(sweep) in model.subthresholdSweep:
            sweep_error_t = np.apply_along_axis(
                compute_mse, 1, sim_output, model.realY[int(sweep), :]
            )
            error_t = error_t + sweep_error_t

        # Spiking sweep errors
        if int(sweep) in model.spikeSweep:
            error_s = np.vstack((error_s, np.hstack(sweep_error_s)))
            temp_min = np.apply_along_axis(
                compute_min_stim, 1, sim_output,
                traces[0].t / second, strt=0.2, end=1.2,
            )
            real_min = compute_min_stim(
                model.realY[int(sweep), :],
                model.realX[int(sweep), :],
                strt=0.2, end=1.2,
            )
            sweep_error_t = np.apply_along_axis(
                compute_mse, 1, temp_min.reshape(-1, 1), real_min,
            )
            error_t = error_t + sweep_error_t

    spiking_vm = np.vstack(spiking_vm)

    # Sum spike errors, replace zero entries with penalty
    error_s = np.nansum(error_s, axis=0)
    error_s[error_s == 0.0] = 99999
    error_s /= len(model.spikeSweep)

    # FI curves
    spikes_return = np.vstack(spikes_full)
    isi_return = np.vstack(isi_full)
    error_t /= (len(model.subthresholdSweep) + len(model.spikeSweep))
    spikes_return, isi_return = (spikes_return.T / model._run_time), isi_return.T

    neuron_wise_isi_hist = np.vstack([
        np.histogram(np.hstack(s), bins=model.bins)[0] if len(s) > 0 else np.zeros(len(model.bins) - 1)
        for s in neuronwise_isi_full
    ])
    unit_wise_isi_e = np.hstack([
        _compute_emd_1d(model.realISIHist, row) for row in neuron_wise_isi_hist
    ]) / 10
    unit_wise_error = np.apply_along_axis(compute_mse, 1, spikes_return, model.realFI)
    error_fi = unit_wise_error
    error_isi = unit_wise_isi_e

    # Vm sanity penalty
    spiking_vm = np.nan_to_num(spiking_vm, nan=9999, posinf=9999, neginf=999)
    max_vm = np.amax(spiking_vm, axis=0)
    bool_max = max_vm > 150
    error_fi[bool_max] *= 100

    error_t = np.nan_to_num(error_t, nan=9999)
    error_fi = np.nan_to_num(error_fi, nan=9999)

    return np.nanmean((error_t, error_fi, error_isi, error_s)), error_t, error_fi, error_isi, error_s


def fi_error(model, param_dict=None, log_scale=False):
    """FI-curve error. Replaces old ``brian2_model.opt_FI``."""
    if param_dict is not None:
        model.set_params(param_dict)
    unit_wise_FI, unit_wise_isi = build_fi_curve(model)
    real_FI = model.realFI

    if log_scale:
        log_sim = np.nan_to_num(np.log10(unit_wise_FI + 1), posinf=0, neginf=0)
        log_real = np.nan_to_num(np.log10(real_FI + 1), posinf=0, neginf=0)
        log_sim_isi = np.nan_to_num(np.log10(unit_wise_isi + 1), posinf=0, neginf=0)
        log_real_isi = np.nan_to_num(np.log10(model.realISI + 1), posinf=0, neginf=0)
        unit_wise_isi_e = np.apply_along_axis(compute_mlse, 1, log_sim_isi, log_real_isi)
        unit_wise_error = np.apply_along_axis(compute_mlse, 1, log_sim, log_real)
    else:
        unit_wise_isi_e = np.apply_along_axis(compute_mse, 1, unit_wise_isi, model.realISI)
        unit_wise_error = np.apply_along_axis(compute_mse, 1, unit_wise_FI, model.realFI)

    return unit_wise_error, unit_wise_isi_e


def build_fi_curve(model, param_dict=None):
    """Build FI curve from simulation. Replaces old ``brian2_model.build_FI_curve``."""
    if param_dict is not None:
        model.set_params(param_dict)

    spikes_full = []
    isi_full = []
    for sweep in np.arange(model.realX.shape[0]):
        spikes, _ = model.run_sim(sweepNumber=int(sweep))
        temp_spike_array = spikes.spike_trains()
        neuron_wise_spikes = []
        neuron_wise_isi = []
        for p in np.arange(model.N):
            pspikes = temp_spike_array[p]
            if len(pspikes) > 0:
                neuron_wise_spikes.append(len(pspikes))
                spike_s = pspikes / ms
                if len(spike_s) > 1:
                    neuron_wise_isi.append(np.nanmean(np.diff(spike_s)))
                else:
                    neuron_wise_isi.append(0)
            else:
                neuron_wise_spikes.append(0)
                neuron_wise_isi.append(0)
        isi_full.append(np.nan_to_num(np.hstack(neuron_wise_isi)))
        spikes_full.append(np.hstack(neuron_wise_spikes))

    spikes_return = np.vstack(spikes_full)
    isi_return = np.vstack(isi_full)
    return spikes_return.T / model._run_time, isi_return.T


def build_feature_curve(model, param_dict):
    """Build feature curves for SBI. Replaces old ``brian2_model.build_feature_curve``."""
    model.set_params(param_dict)

    spikes_full = [[] for _ in np.arange(model.N)]
    isi_full = [[] for _ in np.arange(model.N)]
    subthres_features = [[] for _ in np.arange(model.N)]
    rmp_full = [[] for _ in np.arange(model.N)]
    stim_min = [[] for _ in np.arange(model.N)]

    for i, sweep in enumerate(model.realC):
        spikes, voltage = model.run_sim(sweepNumber=i)
        temp_spike_array = spikes.spike_trains()

        for p in np.arange(model.N):
            pspikes = temp_spike_array[p]
            trace_p = model.get_output_trace(voltage, neuron_idx=p)

            if len(pspikes) > 0:
                spikes_full[p].append(len(pspikes))
                spike_s = pspikes / ms
                if len(spike_s) > 1:
                    isi_full[p].append(np.nanmean(np.diff(spike_s)))
                else:
                    isi_full[p].append(0)
            else:
                spikes_full[p].append(0)
                isi_full[p].append(0)

            # Subthreshold features
            temp_rmp = compute_rmp(trace_p.reshape(1, -1), sweep.reshape(1, -1))
            rmp_full[p].append(temp_rmp)
            if i in model.subthresholdSweep:
                temp_deflection = compute_steady_hyp(trace_p.reshape(1, -1), sweep.reshape(1, -1))
                subthres_features[p].append(temp_deflection)
                temp_min = compute_min_stim(trace_p, voltage[0].t / second, strt=0.2, end=1.2)
                stim_min[p].append(temp_min)

    neuron_avgs = np.vstack([np.nanmean(np.vstack(x), axis=0) for x in rmp_full])
    spikes_return = np.array(spikes_full)
    isi_return = np.array(isi_full)
    min_return = np.array(stim_min)
    sub_return = np.array(subthres_features)
    return_full = np.hstack((spikes_return / model._run_time, isi_return, neuron_avgs, sub_return, min_return))
    return return_full
