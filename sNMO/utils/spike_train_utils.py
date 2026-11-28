"""Spike-train transformation and analysis utilities.

Backend-agnostic loading/casting of spike trains (Brian2, Neo, numpy), ISI
train construction, burst/tonic filtering and state labeling (Ichiyama et al.
2022), binned firing rates, elephant statistic proxies, entropy estimation,
and plotting helpers. Spike times are in seconds; ISIs in ms.
"""
import numpy as np
from scipy import stats
from brian2 import SpikeMonitor, Quantity, second, ms, SpikeGeneratorGroup, units

import matplotlib.pyplot as plt
try:
    import networkx as nx
except:
    print("networkx not installed, some functions will not work")

try: 
    from elephant.statistics import cv2, lv, cv, lvr
except:
    print("elephant not installed, some functions will not work")

try:
    import quantities as pq #elephant uses units, but different from brian2
except:
    print("quantities not installed, some functions will not work")

try:
    from neo import SpikeTrain
except:
    print("quantities or neo not installed, some functions will not work")
    SpikeTrain = np.ScalarType

#% MISC utils %#
#Tools for loading or transforming spike trains

def process_spike_train(st):
    """Convert one spike-train-like object to a plain numpy array (seconds).

    Handles Brian2 Quantities/SpikeMonitors, Neo SpikeTrains, dicts, and
    (nested) lists; other inputs pass through unchanged.
    """
    if isinstance(st, Quantity):
        return st / second
    elif isinstance(st, SpikeTrain):
        return np.array(st)
    elif isinstance(st, SpikeMonitor):
        spike_trains_ = st.spike_trains()
        return [spike_trains_[x] / second for x in spike_trains_.keys()]
    elif isinstance(st, dict):
        return [process_spike_train(v) for k, v in st.items()]
    elif isinstance(st, list):
        return [process_spike_train(x) for x in st]
    elif isinstance(st, np.ndarray):
        return st
    else:
        return st

def cast_backend_spk(spike_trains):
    """Normalize spike trains from any backend into lists of numpy arrays.

    Removes Brian2 units and backend containers; should be applied to inputs
    of all spike-train functions.

    Parameters
    ----------
    spike_trains : list, dict, numpy.ndarray, brian2.SpikeMonitor, or neo.SpikeTrain
        Spike trains in any supported container, times in seconds.

    Returns
    -------
    list of numpy.ndarray
        Spike trains as plain arrays (seconds).
    """
    if isinstance(spike_trains, list) or isinstance(spike_trains, np.ndarray):
        if len(spike_trains) < 1:
            return process_spike_train(spike_trains)
        elif isinstance(spike_trains[0], list) or (isinstance(spike_trains[0], np.ndarray) and isinstance(spike_trains[0], units.fundamentalunits.Quantity)==False):
            return [cast_backend_spk(x) for x in spike_trains]
        else:
            return process_spike_train(spike_trains)
    else:
        return process_spike_train(spike_trains)
    
def build_n_train(isi, n=2, padding=np.nan, truncate=True):
    """Build an n-dimensional lagged ISI array from a 1-D ISI array.

    Used by the Wasserstein distance functions and joint-ISI plots.

    Parameters
    ----------
    isi : numpy.ndarray
        ISI train, in ms.
    n : int, optional
        Number of lag dimensions, by default 2.
    padding : float or callable, optional
        Value (or function of the array) used to fill trailing lags,
        by default NaN (replaced via ``nan_to_num``).
    truncate : bool, optional
        Drop the final padded rows, by default True.

    Returns
    -------
    numpy.ndarray
        Lagged ISI array of shape ``(len(isi) - n + 1, n)`` when truncated.
    """
    isi_corr = isi

    if np.isscalar(padding):
        pass
    elif callable(padding):
        padding = padding(isi_corr)
    else:
        raise Exception("Padding must be a number or a function")

    for p in np.arange(1,n):
         temp = np.hstack((isi, np.full(p, np.nan)))[p:]
         isi_corr = np.vstack((isi_corr, temp))
    isi_corr_out = np.nan_to_num(isi_corr, nan=padding)

    if truncate:
        isi_corr_out = isi_corr_out.T[:-p, :]
    return isi_corr_out

def build_isi_from_spike_train(spike_trains, low_cut=0., high_cut=None, indiv=True):
    """Build ISI arrays (ms) from spike trains (seconds).

    Parameters
    ----------
    spike_trains : list of numpy.ndarray
        Spike trains, times in seconds (any supported backend).
    low_cut : float, optional
        Discard spikes before this time (s), by default 0.
    high_cut : float, optional
        Discard spikes after this time (s), by default None.
    indiv : bool, optional
        Return a list of per-train arrays (True) or one stacked array
        (False), by default True.

    Returns
    -------
    list of numpy.ndarray or numpy.ndarray
        ISI train(s), in ms.
    """
    spike_trains = cast_backend_spk(spike_trains)
    ISI_ = []
    N = len(spike_trains)
    if high_cut is None:
        for u in np.arange(N).astype(np.int32):
            spikes = spike_trains[u]
            spikes_filtered = spikes[spikes>low_cut]
            ISI_.append( np.diff(spikes_filtered)*1000)
    else:
        for u in np.arange(N).astype(np.int32):
            spikes = spike_trains[u]
            spikes_filtered = spikes[np.logical_and(spikes>low_cut, spikes<high_cut)]
            ISI_.append(np.diff(spikes_filtered)*1000)
    
    if indiv==False:
        ISI_ = np.hstack(ISI_)
        if ISI_.shape[0] < 1:
            ISI_ = np.array([3000,3000])
    return ISI_

isi_from_spike_train = build_isi_from_spike_train #alias to old function name

def unweave_spikes(times, ids):
    """Split a flat spike-time array into per-unit arrays by id.

    Returns
    -------
    tuple
        ``(times_list, unique_ids)``.
    """
    ids_ = np.unique(ids)
    times_ = []
    for x in ids_:
        times_.append(times[ids==x])
    return times_, ids_

def weave_spikes(times, ids=None):
    """Flatten per-unit spike arrays into a single time array with unit ids.

    Returns
    -------
    tuple
        ``(times_flat, ids_flat)``; ids are generated from list position when
        not provided.
    """
    times_ = np.hstack(times)
    if ids is None:
        ids_ = np.hstack([np.full(len(x), i) for i, x in enumerate(times)])
    else:
        ids_ = np.hstack(ids)
    return times_, ids_


## ICHIYAMA ET AL. 2022 summary functions

def inter_burst_hist(isi,bins=np.logspace(0,5), low_cut=None):
    """Histogram of inter-burst intervals, plus the raw intervals.

    Parameters
    ----------
    isi : numpy.ndarray
        ISI train, in ms.
    bins : numpy.ndarray, optional
        Histogram bins, by default ``np.logspace(0, 5)``.
    low_cut : float, optional
        Discard bursts preceded by an ISI below this value (legacy).

    Returns
    -------
    tuple
        ``(inter_burst, burst_times)``: normalized histogram and raw
        inter-burst intervals.
    """

    labeled_isi, bursts, interburst = filter_bursts(isi, label_sil=True) #get the bursts
    burst_times = np.cumsum(isi)[np.where(labeled_isi == 3)[0]] #get the burst times
    if low_cut is not None: #legacy code, not sure if this is needed, ideally should be removed
        burst_isis = isi[np.where(labeled_isi == 3)[0]]
        burst_times = burst_times[burst_isis>low_cut]

    burst_times = burst_times[1:] - burst_times[:-1] #get the interburst intervals
    inter_burst = np.histogram(burst_times, bins)[0] #compute the histogram
    inter_burst = inter_burst / inter_burst.sum() #normalize the histogram
    return inter_burst, burst_times


def inter_burst_mean(isi, low_cut=10):
    """Mean and median inter-burst interval derived from :func:`inter_burst_hist`."""
    inter_burst, pre_burst = inter_burst_hist(isi, low_cut=low_cut)
    mean = np.nanmean(pre_burst)
    median = np.nanmedian(pre_burst)
    return mean, median

def preceeding_sil_per_event_len(isi, event_len_bins=np.arange(0, 6), silence=3):
    """Preceding silence duration grouped by burst event length.

    Parameters
    ----------
    isi : numpy.ndarray
        ISI train, in ms.
    event_len_bins : numpy.ndarray, optional
        Bins for burst event length (spikes per burst), by default 0-5.
    silence : float, optional
        Minimum silence (ms) defining a burst onset, by default 3.

    Returns
    -------
    tuple
        ``(event_len_burst_times, event_len_bins)``: list of preceding-silence
        arrays (seconds) per event-length bin, and the bins used.
    """
    labeled_isi, bursts, interburst = filter_bursts(isi, sil=silence, label_sil=True)
    #measure the time between bursts, this is the time between 3's in the labeled isi
    burst_times = isi[np.where(labeled_isi == 3)[0]]/1000 #this is the silences before the burst
    assert len(burst_times) == len(bursts) #make sure we have the same number of bursts as we do silences
    #binarize the event length
    event_length = [len(burst)-1 for burst in bursts] #since our bins are 0-5, we need to subtract 1 from the burst length
    event_length = np.digitize(event_length, event_len_bins, right=True)
    #bin the burst times based on the event length
    event_len_burst_times = []
    for x in event_len_bins:
        if x != event_len_bins[-1]: #open interval final bin
            event_len_burst_times.append(burst_times[event_length==x])
        else:
            event_len_burst_times.append(burst_times[event_length>=x])
    return event_len_burst_times, event_len_bins

def prob_burst_per_isi(isi, bins=np.logspace(0,5), min_isi=3):
    """Probability of a burst occurring after each ISI bin.

    Parameters
    ----------
    isi : numpy.ndarray
        ISI train, in ms.
    bins : numpy.ndarray, optional
        ISI bins, by default ``np.logspace(0, 5)``.
    min_isi : float, optional
        Minimum silence (ms) defining a burst, by default 3.

    Returns
    -------
    numpy.ndarray
        Burst probability per ISI bin.
    """
    results = np.zeros(len(bins))
    labeled_isi, bursts, interburst = filter_bursts(isi, sil=min_isi, label_sil=False) # here we want to be unfiltered, so we set the threshold to min_isi
    #now we need to bin the isi's and count the number of bursts that occur after each isi
    digitize = np.digitize(isi, bins) #here we digitize the isi in
    for bin_idx in np.unique(digitize):
        idxs = np.where(digitize == bin_idx)[0]+1
        idxs = idxs[idxs < len(labeled_isi)]
        num_bursts = np.sum(labeled_isi[idxs] == 1)
        results[bin_idx-1] = num_bursts / len(idxs)
    return results

def tonic_hist(isi):
    """Normalized histogram of tonic (non-burst) pre-ISIs, plus the raw values."""
    train_ = build_n_train(isi)
    less_ = np.logical_and(train_[:,0]>=6,train_[:,1]>=6)
    bins = np.logspace(0,4)
    pre_burst = train_[less_, 0]
    intra_burst = np.histogram(pre_burst, bins)[0]
    intra_burst = intra_burst / intra_burst.sum()
    return intra_burst, pre_burst

#% BINNED SPIKE TRAIN UTILS %#

def _bin_counts(spike_times, bins, binsize):
    """Core binning helper. Counts spikes per bin using [left, right) convention.

    np.histogram makes the *last* bin inclusive on both sides [left, right].
    To enforce strict [left, right) for every bin, we append a sentinel edge
    beyond the real last bin. The sentinel bin is discarded.

    takes:
        spike_times: 1D array of spike times
        bins: 1D array of left-edge bin positions
        binsize: width of each bin (same units as spike_times and bins)
    returns:
        counts: 1D integer array of spike counts per bin, length == len(bins)
    """
    # N+1 real edges, then a sentinel edge so the "real" last bin is not
    # terminal and np.histogram treats it as [left, right) like all others.
    last_edge = bins[-1] + binsize
    sentinel = last_edge + binsize  # value doesn't matter, just needs to be > last_edge
    edges = np.append(bins, [last_edge, sentinel])
    counts, _ = np.histogram(spike_times, bins=edges)
    return counts[:-1]  # drop sentinel bin

def binary_spike_train(TIME, binsize=5, bins=None, end=None, binary=True):
    """Binarize (or bin-count) spike times.

    Bins are treated as histogram edges (N edges -> N-1 counts), using
    [left, right) convention via ``np.histogram``.

    Parameters
    ----------
    TIME : numpy.ndarray
        Spike times, in seconds.
    binsize : float, optional
        Bin width in seconds, by default 5.
    bins : numpy.ndarray, optional
        Explicit bin edges; overrides ``binsize``/``end``.
    end : float, optional
        End time (s); defaults to last spike + ``binsize``.
    binary : bool, optional
        Clip counts to 0/1 (True) or keep counts (False), by default True.

    Returns
    -------
    tuple
        ``(hist, bins)``: the binary/count train and the bin edges used.
    """
    if end is None:
        end = TIME[-1] + binsize
    if bins is None:
        bins = np.arange(0, end, binsize)
    hist, _ = np.histogram(TIME, bins)
    if binary:
        hist[hist>1] = 1
    return hist, bins

def binned_fr(spike_times, end_time, binsize=0.5, bins=None):
    """Binned firing rate of a single neuron (or list of trains).

    Parameters
    ----------
    spike_times : numpy.ndarray or list of numpy.ndarray
        Spike times (s), or list of spike trains.
    end_time : float
        End time of the recording (s).
    binsize : float, optional
        Bin width in seconds, by default 0.5.
    bins : numpy.ndarray, optional
        Explicit left-edge bin positions; overrides ``binsize``.

    Returns
    -------
    tuple
        ``(binned_fr_hz, bins)``: firing rate per bin (Hz; 2-D when multiple
        trains given) and the bins used.
    """
    if bins is None:
        bins = np.arange(0, end_time, binsize)
    else:
        binsize = bins[1] - bins[0]
    #cast the backend
    spike_times = cast_backend_spk(spike_times)

    #inner loop for the binned firing rate
    def _inner_bin_loop(inner_spike):
        counts = _bin_counts(np.asarray(inner_spike), bins, binsize)
        return counts / binsize

    #try to figure out if spike_times is a list of spike trains or a single neuron list of spike times
    if len(spike_times) > 1:
        #check the inner shape
        if np.isscalar(spike_times[0]):
            #this is a list of spike times from a single neuron (probably)
            binned_isi_hz = _inner_bin_loop(spike_times)
        elif isinstance(spike_times[0], np.ndarray): #probably a list of spike trains
            binned_isi_hz = [_inner_bin_loop(x) for x in spike_times]
            #vstack the binned_isi_hz
            binned_isi_hz = np.vstack(binned_isi_hz)
    elif len(spike_times) < 1:
        #this is an empty neuron
        binned_isi_hz = np.zeros(len(bins))
    else:
        #this is a single neuron
        binned_isi_hz = _inner_bin_loop(spike_times[0])
    return binned_isi_hz, bins


def binned_fr_pop(spike_times, end_time, popsize=None, bins=None, binsize=0.5):
    """Mean binned firing rate across a population of neurons.

    Computes per-unit rates via the shared binning path, then averages across
    units; silent neurons contribute 0 Hz.

    Parameters
    ----------
    spike_times : list of numpy.ndarray
        Spike trains, times in seconds.
    end_time : float
        End time of the recording (s).
    popsize : int, optional
        Number of units; defaults to ``len(spike_times)``.
    bins : numpy.ndarray, optional
        Explicit left-edge bin positions; overrides ``binsize``.
    binsize : float, optional
        Bin width in seconds, by default 0.5.

    Returns
    -------
    tuple
        ``(mean_fr_hz, bins)``: population-mean rate per bin and the bins used.
    """
    spike_times = cast_backend_spk(spike_times)
    if popsize is None:
        popsize = len(spike_times)
    if bins is None:
        bins = np.arange(0, end_time, binsize)
    else:
        binsize = bins[1] - bins[0]
    # Compute per-unit FR using the shared _bin_counts path.
    # NOTE: silent neurons (no spikes) contribute FR=0 to the population mean.
    per_unit = np.zeros((popsize, len(bins)))
    for u in range(popsize):
        unit_spikes = np.asarray(spike_times[u])
        if len(unit_spikes) == 0:
            continue
        per_unit[u] = _bin_counts(unit_spikes, bins, binsize) / binsize
    binned_isi_hz = np.nanmean(per_unit, axis=0)
    return binned_isi_hz, bins

def equal_ar_size_from_list(isi_list, padding=np.nan):
    """Pad a list of 1-D arrays to equal length and stack them.

    Parameters
    ----------
    isi_list : list of numpy.ndarray
        Arrays to pad (e.g. ISI trains in ms).
    padding : float or callable, optional
        Padding value, or a function of each array, by default NaN.

    Returns
    -------
    numpy.ndarray
        Stacked array of shape ``(len(isi_list), max_len)``.
    """
    if np.isscalar(padding):
        call_pad = False
    elif callable(padding):
        call_pad = True
    lsize = len(max(isi_list, key=len))
    new_list = []
    for x in isi_list:
        temp_pad = padding(x) if call_pad else padding
        new_list.append(np.hstack((x, np.full((lsize-len(x)), [temp_pad]))))
    return np.vstack(new_list)

def save_spike_train(isi, n=500, rand_num=30, filename='spike_trains.csv'):
    """Save a random sample of spike trains to CSV.

    Parameters
    ----------
    isi : list
        Spike trains (Brian2 Quantities, seconds).
    n : int, optional
        Upper bound of the unit index range sampled, by default 500.
    rand_num : int, optional
        Number of trains to sample, by default 30.
    filename : str, optional
        Output CSV path.
    """

    units_index = np.random.randint(0,n, rand_num)
    isi_trains = []
    for x in units_index:
        train = isi[x] / second
        isi_trains.append(train)
    isi_out = equal_ar_size_from_list(isi_trains)
    np.savetxt(f"{filename}", isi_out.T, fmt='%.18f', delimiter=',')

def save_spike_train_col(isi, filename='spike_trains_col.csv'):
    """Save spike trains to CSV, one column per train."""
    train = isi.i
    time = isi.t
    isi_out = np.vstack((train, time))
    np.savetxt(f"{filename}", isi_out.T, fmt='%.18f', delimiter=',')


def filter_bursts(isi, sil=25, burst=8, intraburst=25, label_sil=False, binary=False, only_initial=False):
    """Label bursts, intraburst, and tonic spikes in an ISI train.

    Default thresholds follow Ichiyama et al. 2021.

    Parameters
    ----------
    isi : numpy.ndarray
        ISI train, in ms.
    sil : float, optional
        Minimum pre-burst silence (ms), by default 25.
    burst : float, optional
        Maximum intra-burst ISI at burst onset (ms), by default 8.
    intraburst : float, optional
        Maximum ISI continuing a burst (ms), by default 25.
    label_sil : bool, optional
        Label the pre-burst silence (as 3), by default False.
    binary : bool, optional
        Collapse labels to 0/1, by default False.
    only_initial : bool, optional
        With ``binary``, keep only initial burst spikes, by default False.

    Returns
    -------
    tuple
        ``(labeled_isi, bursts, non_burst)``: label array (0 none, 1 burst,
        2 intraburst, 3 silence), list of burst ISI arrays, and the non-burst
        ISIs.
    """
    n_train = build_n_train(isi, 2)
    silences_ind = np.where(np.logical_and(n_train[:,0]>=sil, n_train[:,1]<=burst))[0] #intial burst should have a silence of sil ms, and a burst of burst ms
    labeled_isi = np.zeros(isi.shape[0]) #0 is no burst, 2 is intraburst, 1 is burst
    bursts = [] #now we need to find the 'end' of the burst and label the intraburst
    for x in silences_ind: #for each silence
        temp_isi = isi[int(x)+1:] #get the isi after the silence
        end_x = x+1 #start the start of the burst
        for i in temp_isi: #for each isi after the silence
            if i >= intraburst: #if the isi is greater than the intraburst time
                break
            else:
                end_x += 1 #otherwise increment the end of the burst
        labeled_isi[int(x)+1:end_x]=2 #label the intraburst
        bursts.append(isi[int(x):end_x]) #append the burst to the list
    labeled_isi[silences_ind+1] = 1 #label the burst
    #if we want to label the silence as part of the burst
    if label_sil:
        labeled_isi[silences_ind] = 3 #label the silence, as part of the burst
    non_burst = isi[labeled_isi==0] #get the non burst
    #if 
    if binary and not only_initial:
        labeled_isi = np.clip(labeled_isi, 0, 1)
    elif binary and only_initial:
        labeled_isi[labeled_isi==2] = 0
        labeled_isi[labeled_isi==3] = 0
    return labeled_isi, bursts, non_burst

def filter_tonic(isi, sil=25, burst=8, intraburst=50):
    """Label tonic spikes (ISIs above threshold on both sides), excluding bursts.

    Parameters
    ----------
    isi : numpy.ndarray
        ISI train, in ms.
    sil : float, optional
        Minimum pre-burst silence (ms), by default 25.
    burst : float, optional
        Maximum burst-onset ISI (ms), by default 8.
    intraburst : float, optional
        Minimum ISI on both sides for a tonic spike (ms), by default 50.

    Returns
    -------
    tuple
        ``(labeled_isi, tonic_spikes, non_tonic)``: label array (1 = tonic),
        the tonic ISIs, and everything else.
    """

    #first we actually need to find the bursts
    labeled_bursts, _, _ = filter_bursts(isi, label_sil=False, binary=True)


    n_train = build_n_train(isi, 2)
    silences_ind = np.where(np.logical_and(n_train[:,0]>=sil, n_train[:,1]<=burst))[0] #intial burst should have a silence of sil ms, and a burst of burst ms
    probable_tonic = np.where(np.logical_and(n_train[:,0]>=intraburst, n_train[:,1]>=intraburst))[0]
    
    labeled_isi = np.zeros(isi.shape[0]) #0 is no burst, 2 is intraburst, 1 is burst, 3 is silence
    labeled_isi[probable_tonic] = 1


    labeled_isi[silences_ind] = 0 # silences that pre
    #also need to remove the bursts
    labeled_isi[labeled_bursts==1] = 0
    tonic_spikes = isi[labeled_isi==1]
    non_tonic = isi[labeled_isi==0]
    return labeled_isi, tonic_spikes, non_tonic



STATE_DICT = {
    0: 'unclassified',
    1: 'tonic',
    2: 'intraburst',
    3: 'burst',}

STATE_DICT_NEW = {
    0: 'quiet',
    1: 'tonic',
    2: 'mix',
    3: 'burst',}

def state_to_str(state, Label_Dict=STATE_DICT_NEW):
    """Convert integer state label(s) to string(s) via ``Label_Dict``."""
    if isinstance(state, int):
        return Label_Dict[state]
    elif isinstance(state, np.ndarray):
        return [Label_Dict[x] for x in state]
    else:
        raise Exception("State must be an int or numpy array")
    
def state_to_int(state, Label_Dict=STATE_DICT_NEW):
    """Convert string state label(s) to integer(s) via ``Label_Dict``."""
    if isinstance(state, str):
        return list(Label_Dict.keys())[list(Label_Dict.values()).index(state)]
    elif isinstance(state, np.ndarray):
        return [list(Label_Dict.keys())[list(Label_Dict.values()).index(x)] for x in state]
    else:
        raise Exception("State must be a string or numpy array")

def compute_states(isi, spike_train=None, sil=25, burst=8, intraburst=25, tonic_state_thres = 2, burst_state_thres = 0.05,
                bins=None, binwidth=3000, rolling_mean=True, binary=True, bin_signal_kwargs={'bin_func':np.sum, "lags": 1*1000}, rm_kwargs={'window_n': 3, 'padding': np.nanmean}):
    """Classify binned firing into quiet/tonic/mix/burst states.

    Follows Ichiyama et al. 2021 and Mestern et al. 2025 (in prep): labels
    bursts and tonic spikes, bins the label signals, and thresholds the binned
    rates into states.

    Parameters
    ----------
    isi : numpy.ndarray
        ISI train, in ms, shape ``(n_spikes,)``.
    spike_train : numpy.ndarray, optional
        Absolute spike times (ms); computed from ``isi`` when None.
    sil : float, optional
        Minimum pre-burst silence (ms), by default 25.
    burst : float, optional
        Maximum burst-onset ISI (ms), by default 8.
    intraburst : float, optional
        Maximum intra-burst ISI (ms), by default 25.
    tonic_state_thres : float, optional
        Tonic rate threshold (Hz), by default 2.
    burst_state_thres : float, optional
        Burst rate threshold (Hz), by default 0.05.
    bins : numpy.ndarray, optional
        Bin edges (ms); generated from ``binwidth`` when None.
    binwidth : float, optional
        Bin width in ms, by default 3000.
    rolling_mean : bool, optional
        Smooth binned rates with a rolling mean, by default True.
    binary : bool, optional
        Unused, by default True.
    bin_signal_kwargs : dict, optional
        Extra kwargs for :func:`bin_signal`.
    rm_kwargs : dict, optional
        Extra kwargs for :func:`rolling_window`.

    Returns
    -------
    tuple
        ``(state, binned_burst, binned_tonic)``: integer state per bin
        (0 quiet, 1 tonic, 2 mix, 3 burst) and the binned burst/tonic rates.
    """
    if bins is None:
        bins = np.arange(0, np.max(np.cumsum(isi)), binwidth)
    elif bins is not None:
        bins = bins
        binwidth  = bins[1] - bins[0]

    if spike_train is None:
        abs_spike_times = np.cumsum(isi)
    else:
        abs_spike_times = spike_train

    #filter the bursts and tonic spikes
    labelb, bursts, non_bursts = filter_bursts(isi, burst=burst, sil=sil, intraburst=intraburst, binary=True, only_initial=True)
    labelt, tonic, non_tonic = filter_tonic(isi, sil=sil, intraburst=intraburst,)
    _, binned_burst = bin_signal(abs_spike_times, labelb, bins=bins, **bin_signal_kwargs)
    _, binned_tonic = bin_signal(abs_spike_times, labelt, bins=bins, **bin_signal_kwargs)

    #transform into a rate
    binned_burst = binned_burst / (binwidth /1000) #convert to rate
    binned_tonic = binned_tonic / (binwidth /1000) #convert to rate

    #compute the rolling means
    if rolling_mean:
        rolling_bins, binned_burst = rolling_window(bins, binned_burst, **rm_kwargs)
        binned_burst = np.nanmean(binned_burst, axis=1)
        rolling_bins, binned_tonic = rolling_window(bins, binned_tonic, **rm_kwargs)
        binned_tonic = np.nanmean(binned_tonic, axis=1)
    
    #compute the mean of the states
    #classify the state as either burst or tonic
    state = np.zeros(binned_burst.shape)
    tonic_states = np.where(np.logical_and(binned_burst <= burst_state_thres, binned_tonic >= tonic_state_thres))[0]
    burst_states = np.where(np.logical_and(binned_burst >= burst_state_thres, binned_tonic <= tonic_state_thres))[0]
    #transition states are not used in the paper 2022, but are included here for completeness
    transition_states = np.where(np.logical_and(binned_burst >= burst_state_thres, binned_tonic >= tonic_state_thres))[0]
    #silence_states = np.where(np.logical_and(binned_burst <= burst_state_thres, binned_tonic < tonic_state_thres))[0] commented out as this is not used in the paper
    #also this is basically the same as 0
    state[transition_states] = 2
    state[tonic_states] = 1
    state[burst_states] = 3

    state = np.array(state, dtype=int)

    return state, binned_burst, binned_tonic
    

def spikes_per_burst(isi):
    """ Computes the number of spikes per burst. This is used for the joint-ISI plots, and firing statistics.
    """
    labels, burst, non_burst = filter_bursts(isi)
    lens = []
    for x in burst:
        lens.append(len(x)+1)
    bins = np.arange(2,max(lens))
    hist = np.histogram(lens, bins)
    return lens, hist, bins

def rolling_padding(arr, window_n, padding=np.nanmean):
    """
    Rolling padding for 1D data.
    """
    if callable(padding):
        padding = padding(arr)
    elif isinstance(padding, np.number):
        padding = padding
    elif isinstance(padding, np.ndarray):
        padding = padding[0]
    elif isinstance(padding, str):
        if padding == 'mean':
            padding = np.nanmean(arr)
        elif padding == 'median':
            padding = np.nanmedian(arr)
        elif padding == 'same':
            padding = arr[-window_n] if len(arr) > window_n else np.nan
        elif padding == 'edge':
            padding = arr[-1] if len(arr) > 0 else np.nan
        else:
            padding = np.nan
    return padding

def rolling_window(X, Y, window_n, padding='same'):
    """
    Rolling window for 1D data.
    """
    X = np.asarray(X)
    Y = np.asarray(Y)

    isi_corr = Y
    for p in np.arange(1, window_n):
         temp = np.hstack((Y, np.full(p, np.nan)))[p:]
         isi_corr = np.vstack((isi_corr, temp))
    
    #if the padding is a function, apply it to the data
    padding = rolling_padding(Y, window_n, padding)
    #if the padding is a number, fill with that number
    Y_ = np.nan_to_num(isi_corr, nan=padding)
    return X, Y_.T


def bin_signal(X, Y, bins=None, bin_func=np.nanmean, padding='same', lags=None):
    """Bin a signal ``Y`` sampled at positions ``X`` into discrete bins.

    Bins are specified as left-edges; each bin spans [left, right). The output
    has ``len(bins)`` values, one per left-edge; the last bin is synthesized
    as ``[bins[-1], bins[-1] + dt)`` with ``dt = bins[-1] - bins[-2]``.

    Parameters
    ----------
    X : numpy.ndarray
        Sample positions (same units as ``bins``).
    Y : numpy.ndarray
        Signal values corresponding to ``X``.
    bins : numpy.ndarray, optional
        Left-edge bin positions; auto-generated from the ``X`` range when
        None.
    bin_func : callable, optional
        Aggregation per bin (e.g. ``np.sum``, ``np.nanmean``); if None, raw
        per-bin values are returned as a list of arrays.
    padding : {'same', 'edge'} or float or callable, optional
        Edge-padding strategy; only applied when ``bin_func`` is
        ``np.nanmean``, by default 'same'.
    lags : float, optional
        Expand each bin by +/- ``lags``, creating overlapping windows,
        by default None.

    Returns
    -------
    tuple
        ``(bins, Y_)``: the original left-edge bins and the binned values
        (1-D array when ``bin_func`` is set, else list of arrays).
    """
    if bins is None:
        bins = np.arange(np.min(X), np.max(X)+0.1, 0.1)
        _bins = np.copy(bins)
    else:
        _bins = np.copy(bins)

    #handle lags
    if lags is not None:
        #create a new array of bins
        new_bins = []
        for i, x in enumerate(bins[:-1]):
            new_bins.append([bins[i]-lags, bins[i+1]+lags])
        new_bins.append([bins[-1]-lags, bins[-1]+lags])    
        bins = np.array(new_bins)
    else:
        new_bins = []
        for i, x in enumerate(bins[:-1]):
            new_bins.append([x, bins[i+1]])
        new_bins.append([bins[-1], bins[-1]+(bins[-1]-bins[-2])])
        bins = np.array(new_bins)


    if padding is not None and bin_func is np.nanmean:
        #pad y with padding function if 
        pad_val = rolling_padding(Y, 3, padding)
        n_pad = len(bins)
        Y = np.hstack((np.full(n_pad, pad_val), Y, np.full(n_pad, pad_val)))
        X = np.hstack((np.full(n_pad, bins[0, 0] - 1e-12), X, np.full(n_pad, bins[-1, 0])))

    if bin_func is not None:
        Y_ = np.zeros(len(bins))
        for i in np.arange(len(bins)):
            Y_[i] = bin_func(Y[(X >= bins[i,0]) & (X < bins[i,1])])
        
        Y_ = np.nan_to_num(Y_)
        
    else:
        #no bin function, just return the values in each bin
        Y_ = [[] for x in bins]
        for i in np.arange(len(bins)):
            Y_[i] = Y[(X >= bins[i, 0]) & (X < bins[i, 1])]
        #force the bins into a numpy array?
        #fill the last bin
        
    
    return _bins, Y_



def bin_ISI_backfill(X, Y, bins=None, bin_func=np.nanmean, padding='same'):
    """Similar to bin_signal, but backfills missing bins with the previous bin's value.

    .. deprecated:: Use bin_signal instead. This function is unused and may be removed.
    """
    if bins is None:
        bins = np.arange(np.min(X), np.max(X)+0.1, 0.1)
    
    if padding is not None and bin_func is np.nanmean:
        #pad y with padding function if 
        pad_val = rolling_padding(Y, 3, padding)
        Y = np.hstack((np.full(bins.shape, pad_val), Y, np.full(bins.shape, pad_val)))
        X = np.hstack((np.full(bins.shape, bins[0]-(1e-12)), X, np.full(bins.shape, bins[-1])))
    
    if bin_func is not None:
        Y_ = np.zeros(len(bins))
        for i in np.arange(len(bins)-1):
            bin_data = bin_func(Y[(X >= bins[i]) & (X < bins[i+1])])
            if np.isnan(bin_data):
                bin_data = Y_[i-1]
            Y_[i] = bin_data
        #fill the last bin
        Y_[-1] = bin_func(Y[X >= bins[-1]])
        #Y_ = np.nan_to_num(Y_)
    if bin_func is None:
        Y_ = [[] for x in bins]
        for i in np.arange(len(bins)-1):
            bin_data = Y[(X >= bins[i]) & (X < bins[i+1])]
            if len(bin_data) == 0:
                if np.isscalar(Y_[i-1])==False:
                    bin_data = Y_[i-1]
                else:
                    bin_data = Y_[i-1][-1]
            Y_[i] = bin_data
        #fill the last bin
        Y_[-1] = Y[X >= bins[-1]]
    return bins, Y_


def statistic_spikes(spikes, stat_fun=np.mean, window=10):
    """Rolling-window statistic (e.g. CV2, rate) over each spike train, binned in time.

    Parameters
    ----------
    spikes : list of numpy.ndarray
        Spike trains, times in seconds.
    stat_fun : callable, optional
        Statistic applied per rolling window, by default ``np.mean``.
    window : int, optional
        Rolling window length (in ISIs), by default 10.

    Returns
    -------
    tuple
        ``(bins, stat)``: time bins and the per-unit binned statistic,
        shape ``(n_units, n_bins)``.
    """
    spikes = cast_backend_spk(spikes)
    cv2_ = []
    for unit in np.arange(len(spikes)):
        isi = np.diff(spikes[unit]/ms)
        isi_rolling_x, isi_rolling_y = rolling_window(spikes[unit], isi, window, 0)
        cv2_temp = np.apply_along_axis(stat_fun, 1, isi_rolling_y)
        cv2_.append(bin_signal(isi_rolling_x, cv2_temp, bins=np.arange(5, 800.5, 1))[1])
    bins, _ = bin_signal(isi_rolling_x, cv2_temp, bins=np.arange(5, 800.5, 1))
    cv2_ = np.vstack(cv2_)
    return bins, cv2_


def build_networkx_graph(EI_Conn, IE_Conn, N=1000, I_strt_idx=500):
    """Builds a networkx graph from the EI and IE connections
    Takes:
    EI_conn: a list of tuples of the form (E, I)
    IE_conn: a list of tuples of the form (I, E)
    I_st_idx: The reference index for the I neurons
    """
    if I_strt_idx is None:
        I_strt_idx = np.amax(EI_Conn[:,0])

    G = nx.DiGraph()
    G.add_nodes_from(np.arange(N))

    #figure out if the use accidentally passed in the wrong shape
    if EI_Conn.shape[1] == 2:
        pass
    elif EI_Conn.shape[0] == 2 and EI_Conn.shape[1] != 2:
        #transpose the array
        print("EI_conn we think is (2, N) instead of (N, 2), transposing")
        EI_Conn = EI_Conn.T
    else:
        print("EI_conn is not the right shape, we think it should be (N, 2), but it might not be")
    
    if IE_Conn.shape[1] == 2:
        pass
    elif IE_Conn.shape[0] == 2 and IE_Conn.shape[1] != 2:
        #transpose the array
        print("IE_conn we think is (2, N) instead of (N, 2), transposing")
        IE_Conn = IE_Conn.T
    else:
        print("IE_conn is not the right shape, we think it should be (N, 2), but it might not be")
    
    EI_adjusted = np.column_stack((EI_Conn[:, 0],EI_Conn[:, 1] + I_strt_idx))
    IE_adjusted = np.column_stack((IE_Conn[:, 0] + I_strt_idx,IE_Conn[:, 1]))
    full_connection_array = np.vstack((EI_adjusted, IE_adjusted))
    G.add_edges_from(full_connection_array)
    return G


def build_kde(isi_corr):
    """Gaussian KDE over a log10-transformed joint ISI array."""
    isi_corr = np.log10(isi_corr)[:-1]
    unit_kde = stats.gaussian_kde(isi_corr.T)
    return unit_kde

#% Plotting Functions %#
# Functions to plot isi trains in various manners

def plot_patterns(spikes, unit_idx=1, n=500, rand_num=500, figsize=(25,5), fig_num=7, colour=True, random=True):
    """Plot ISI-over-time patterns per unit, as in Ichiyama et al. 2021.

    Parameters
    ----------
    spikes : list of numpy.ndarray
        Spike trains, times in seconds.
    unit_idx : int, optional
        Unit to plot when plotting a single unit, by default 1.
    n : int, optional
        Number of units (or upper index bound when sampling), by default 500.
    rand_num : int, optional
        Number of random units sampled, by default 500.
    figsize : tuple, optional
        Figure size.
    fig_num : int, optional
        Figure number, by default 7.
    colour : bool, optional
        Colored (True) or grey (False) markers, by default True.
    random : bool, optional
        Sample random units (True) or take the first ones (False).

    Returns
    -------
    matplotlib.figure.Figure
        The figure plotted into.
    """
    spikes = cast_backend_spk(spikes)
    fig = plt.figure(fig_num,  figsize=figsize )
    if random:
        units_index = np.random.randint(0,n, rand_num)
    else:
        if n>1:
            units_index = np.arange(0, unit_idx)
        else:
            units_index = [unit_idx]
    for x in units_index:
        u_isi = spikes[x]
        if len(u_isi) > 0:
            time =  u_isi
            u_isi = (np.diff(u_isi))*1000
            color = ['red', 'blue', 'green', 'purple', 'orange']
            plt.ylim( (1, pow(10,3.5)))
            if colour:
                plt.scatter(time, np.hstack((0,u_isi)), alpha=0.5)
            else:
                plt.scatter(time, np.hstack((0,u_isi)), alpha=0.5, c='grey')
            plt.yscale('log')
            plt.title(f'Unit {x}')
    return fig


def plot_xy(isiarray, lwl_bnd=0, up_bnd=4, fignum=2, color='k', alpha=0.05):
    """Joint-ISI (pre vs post) scatter plot on log axes, as in Ichiyama et al. 2021.

    Parameters
    ----------
    isiarray : numpy.ndarray
        2-D ISI array (ms), e.g. from :func:`build_n_train`.
    lwl_bnd : float, optional
        Log10 lower axis bound, by default 0.
    up_bnd : float, optional
        Log10 upper axis bound, by default 4.
    fignum : int, optional
        Figure number, by default 2.
    color : str, optional
        Marker color, by default 'k'.
    alpha : float, optional
        Marker alpha, by default 0.05.

    Returns
    -------
    matplotlib.figure.Figure
        The figure plotted into.
    """
    plt.figure(fignum, figsize=(10,10))
    if isiarray.shape[0] > 0:
        plt.scatter(isiarray[:,0],isiarray[:,1], marker='o', alpha=alpha, color=color)
    plt.ylim( (pow(10,lwl_bnd), pow(10,up_bnd)) )
    plt.xlim( (pow(10,lwl_bnd), pow(10,up_bnd)) )
    plt.yscale('log')
    plt.xscale('log')
    plt.ylabel('post isi (ms)')
    plt.xlabel('pre isi (ms)')
    return plt.gcf()

def plot_isi_hist(ISI, fignum=99):
    """Plot a log-binned ISI histogram."""
    log_bins = np.logspace(0,4)
    plt.figure(fignum)
    plt.clf()
    plt.hist(ISI, log_bins)
    plt.xscale('log')
    plt.title("Network isi Dist")
    
def plot_intra_burst(isi, fignum=100, low_cut=10):
    """Plot the pre-burst (inter-burst) interval histogram; returns the normalized histogram."""
    intra_burst, pre_burst = inter_burst_hist(isi, low_cut=low_cut)
    log_bins = np.logspace(0,4)
    plt.figure(fignum)
    plt.clf()
    plt.hist(pre_burst, log_bins)
    plt.xscale('log')
    plt.title("Pre Burst Interval")
    return intra_burst

def plot_switching_units(isi, switch, num, burst_thres=0.2, tonic_thres=0.1, n=500, figsize=(25,5), colour=True):
    """Plot units that switch from bursting to tonic firing around time ``switch``.

    Parameters
    ----------
    isi : list
        Spike trains (Brian2 Quantities, seconds).
    switch : float
        Time (s) splitting the burst and tonic epochs.
    num : int
        Number of qualifying units to plot.
    burst_thres : float, optional
        Minimum burst index before the switch, by default 0.2.
    tonic_thres : float, optional
        Maximum burst index after the switch, by default 0.1.
    n : int, optional
        Number of units scanned, by default 500.
    figsize : tuple, optional
        Figure size per unit.
    colour : bool, optional
        Unused, by default True.

    Returns
    -------
    int
        Number of units passing both thresholds.
    """
    units_index = np.arange(n)
    good_units = []
    for x in units_index:
        u_isi = isi[x] / second
        if len(u_isi) > 0:
            start_isi = np.diff(u_isi[u_isi<switch]) * 1000
            end_isi = np.diff(u_isi[u_isi>=switch]) * 1000
            if len(start_isi)>0 and len(end_isi)>0:
                bursting = (100>enforce_burst(start_isi, burst_thres))
                no_burst = (100>enforce_no_burst(end_isi, tonic_thres))
                if np.logical_and(bursting, no_burst):
                    good_units.append(x)
    print(len(good_units))
    if len(good_units) >= num:
        units_to_use = np.random.choice(good_units, num, replace=False)
        for x in units_to_use:
                plt.figure(x,  figsize=figsize )
                plt.clf()
                u_isi = isi[x] / second
                time =  u_isi
                u_isi = 1/(np.diff(u_isi))
                color = ['red', 'blue', 'green', 'purple', 'orange']
                plt.ylim( (pow(10,-1), pow(10,3)) )
                plt.scatter(time, np.hstack((0,u_isi)), alpha=0.7, c='k')
                plt.yscale('log')
                plt.title(f'Unit {x}')
    else:
        print("not enough units passing the threshold")
    return len(good_units)
            


## Elephant functions

#these functions are proxy functions for the elephant functions, and are used to cast the data into the correct format

def _checklen(data):#length check for cv2 and lv, as they require at least 3 data points
    if len(data) < 2:
        return False
    else:
        return True

def ecv2(isi):
    """CV2 of the ISI train; proxy for ``elephant.statistics.cv2``.

    Parameters
    ----------
    isi : numpy.ndarray or list of numpy.ndarray
        ISI train(s), in ms.

    Returns
    -------
    float or list of float
        CV2 per train; NaN for trains with fewer than 2 ISIs.
    """
    isi = cast_backend_spk(isi)
    cv2_ = []
    if len(np.array(isi, dtype=object).shape) > 1:
        for i in isi:
            if _checklen(isi):
                cv2_.append(cv2(isi*pq.ms))
            else:
                cv2_.append(np.nan)
    else:
        if _checklen(isi):
            cv2_ = cv2(isi*pq.ms)
        else:
            cv2_ = np.nan
    return cv2_

def elv(isi):
    """Local variation (Lv) of the ISI train; proxy for ``elephant.statistics.lv``.

    Returns NaN for trains with fewer than 2 ISIs.
    """
    isi = cast_backend_spk(isi)
    lv_ = []
    if len(np.array(isi, dtype=object).shape) > 1:
        for i in isi:
            if _checklen(isi):
                lv_.append(lv(isi*pq.ms))
            else:
                lv_.append(np.nan)
    else:
        if _checklen(isi):
            lv_ = lv(isi*pq.ms)
        else:
            lv_ = np.nan
    return lv_

def elvr(isi, r=5*pq.ms):
    """Revised local variation (LvR) of the ISI train; proxy for ``elephant.statistics.lvr``.

    Returns NaN for trains with fewer than 2 ISIs.
    """
    isi = cast_backend_spk(isi)
    lv_ = []
    if len(np.array(isi, dtype=object).shape) > 1:
        for i in isi:
            if _checklen(isi):
                lv_.append(lvr(isi*pq.ms, R=r))
            else:
                lv_.append(np.nan)
    else:
        if _checklen(isi):
            lv_ = lvr(isi*pq.ms)
        else:
            lv_ = np.nan
    return lv_

def pcv2(isi):
    """Pointwise CV2 of an ISI train (ms): per-ISI-pair local variability."""
    
    def _inner_cv2(a):
        numer = 2*np.abs(a[1:] - a[:-1])
        denom = a[1:] + a[:-1]
        return numer/denom

    isi = cast_backend_spk(isi)
    pcv2_ = []
    if len(np.array(isi, dtype=object).shape) > 1:
        for i in isi:
            if _checklen(isi):
                pcv2_.append(_inner_cv2(isi*pq.ms))
            else:
                pcv2_.append(np.nan)
    else:
        if _checklen(isi):
            pcv2_ = _inner_cv2(isi*pq.ms)
        else:
            pcv2_ = np.nan
    return pcv2_


#% Distance functions %#
#Various Functions (and internal functions) to measure distances between spike trains
#mostly focused on time-indepedent distances

MOVED  = "TO SNMO"


#% STRONG ET AL. 1998 ENTROPY RATE %#
# Direct-method Shannon entropy rate of a spike train, following:
#   [1] Strong, Koberle, de Ruyter van Steveninck & Bialek (1998),
#       "Entropy and Information in Neural Spike Trains",
#       Phys. Rev. Lett. 80:197-200.  (Eqs. 1, 3, 5, 6, 7)
#   [2] Panzeri, Senatore, Montemurro & Petersen (2007),
#       "Correcting for the Sampling Bias Problem in Spike Train Information
#       Measures", J. Neurophysiol. 98:1064-1072.  (QE data fractions; bias
#       direction; Ns/R undersampling rule of thumb, their Eq. 4)
#   [3] Ma (1981), J. Stat. Phys. 26:221.  (coincidence lower bound)
#   [4] Borst & Theunissen (1999), "Information theory and neural coding",
#       Nat. Neurosci. 2:947-957.  (direct method context; resampling error
#       bars, their ref. 29; limiting-time-resolution interpretation)
# Only the total entropy rate S(dt) is estimated. Noise entropy N(dt) and
# mutual information (Rinfo = S - N, [1] p.197) require repeated
# frozen-stimulus trials, which spontaneous recordings do not provide.


def _epoch_bin_counts(spike_times_s, epochs, dt_s):
    """Discretize spikes into count letters per epoch ([1] p.197: "discretizing
    the spike train into time bins of size dt").

    Letters are spike COUNTS, not binary — [1] used 0/1 letters at dt = 3 ms;
    counts generalize safely to large dt where bins hold many spikes
    (overflow-safe; no clipping).
    takes:
        spike_times_s: 1D array of spike times (s)
        epochs: list of (t_start, t_end) tuples (s), assumed disjoint
        dt_s: bin width dt (s)
    returns:
        counts_list: list of 1D int count arrays, one per epoch
        n_spikes: number of spikes falling inside the binned epochs
        duration_s: total binned duration (s)
    """
    spike_times_s = np.asarray(spike_times_s, dtype=float)
    counts_list = []
    n_spikes = 0
    duration_s = 0.0
    for (t0, t1) in epochs:
        n_bins = int(np.floor((t1 - t0) / dt_s + 1e-9))
        if n_bins < 1:
            continue
        edges = t0 + dt_s * np.arange(n_bins + 1)
        c, _ = np.histogram(spike_times_s, bins=edges)
        counts_list.append(c.astype(np.int64))
        n_spikes += int(c.sum())
        duration_s += n_bins * dt_s
    return counts_list, n_spikes, duration_s


def _words_from_counts(counts, L):
    """Sliding T-window words of L letters within one epoch ([1] p.197:
    "examining segments of the spike train in windows of length T, so that
    each possible neural response is a 'word' with T/dt symbols").
    Words never span epoch boundaries."""
    n = counts.size
    if n < L:
        return np.empty((0, L), dtype=counts.dtype)
    return np.stack([counts[i:n - L + 1 + i] for i in range(L)], axis=1)


def _word_ids(words):
    """Integer id per unique word via a row-hash (void view). Overflow-safe
    for any count magnitude, unlike binary bit-packing."""
    w = np.ascontiguousarray(words)
    void = w.view(np.dtype((np.void, w.dtype.itemsize * w.shape[1]))).ravel()
    _, ids = np.unique(void, return_inverse=True)
    return ids


def _plugin_entropy_bits(ids):
    """Naive (plug-in) word entropy, Eq. 1 of [1]:
    S_naive = -sum_i p_i log2 p_i."""
    c = np.bincount(ids)
    c = c[c > 0]
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def _size_extrapolated_entropy_bits(ids):
    """Infinite-data-size extrapolation, Eq. 3 of [1]:
        S_naive(T, dt; size) = S(T, dt) + S1/size + S2/size^2
    evaluated on data fractions {N, N/2, N/4} averaged over the disjoint
    halves/quarters (Quadratic Extrapolation convention of [2]). The plug-in
    entropy is biased DOWNWARD (Miller 1955; Paninski 2003; [2] Fig. 2), so
    the intercept S0 normally lies at or above the full-data naive value.
    returns:
        S0: extrapolated entropy (bits/word)
        S_naive_full: full-data plug-in entropy (bits/word)
    """
    N = ids.size
    S_full = _plugin_entropy_bits(ids)
    S_half = np.mean([_plugin_entropy_bits(ids[:N // 2]),
                      _plugin_entropy_bits(ids[N // 2:])])
    S_quarter = np.mean([_plugin_entropy_bits(ids[j * N // 4:(j + 1) * N // 4])
                         for j in range(4)])
    # x = inverse data fraction (1/size up to a constant absorbed in S1, S2)
    x = np.array([1.0, 2.0, 4.0])
    y = np.array([S_full, S_half, S_quarter])
    coef = np.polyfit(x, y, 2)  # exact quadratic through 3 points
    S0 = float(coef[2])  # value at x -> 0, i.e. infinite data
    return S0, S_full


def _ma_bound_bits(words, ids):
    """Ma coincidence lower bound, Eq. 5 of [1] (after [3]):
        S_Ma = -sum_{Nsp} P(Nsp) log2[ P(Nsp) * 2 n_c(Nsp) /
                                       (N_obs(Nsp) (N_obs(Nsp) - 1)) ]
    with coincidences n_c counted within fixed-spike-count word classes,
    because the bound is tightest for near-uniform distributions ([1] p.199).
    Classes with N_obs < 2 are skipped and zero-coincidence classes clipped to
    n_c = 1; both choices lower the bound, keeping it a valid lower bound.
    """
    N = words.shape[0]
    nsp = words.sum(axis=1)
    S_ma = 0.0
    for k in np.unique(nsp):
        m = nsp == k
        Nk = int(m.sum())
        if Nk < 2:
            continue
        ck = np.bincount(ids[m])
        ck = ck[ck > 0]
        n_c = max(int((ck * (ck - 1) // 2).sum()), 1)
        Pk = Nk / N
        Pc_k = 2.0 * n_c / (Nk * (Nk - 1.0))
        S_ma += -Pk * np.log2(Pk * Pc_k)
    return float(S_ma)


_STRONG_NAN_SUMMARY = dict(
    S_bps=np.nan, S_bps_se=np.nan, S_bps_jk_se=np.nan,
    S_bits_per_spike=np.nan, plateau_upper_bound_bps=np.nan,
    ma_lower_bound_bps=np.nan, ma_consistent=False, n_spikes=0,
    duration_s=0.0, K_max=0, multi_spike_bin_frac=np.nan, K_warn=np.nan)


def _strong_failure(reason, **overrides):
    summary = dict(_STRONG_NAN_SUMMARY, reason=reason, **overrides)
    return {"summary": summary, **summary,
            "T_s": np.array([]), "S_T": np.array([]),
            "S_T_naive": np.array([]), "ma_bps_T": np.array([]),
            "usable_T": np.array([], dtype=bool), "dt_s": np.nan,
            "fit_coef": None}


def _strong_core(spike_times_s, epochs, dt_s, l_max, min_words):
    """Single pass of the Strong et al. [1] direct-method pipeline."""
    if len(epochs) == 0:
        return _strong_failure("no epochs")
    counts_list, n_spikes, duration_s = _epoch_bin_counts(
        spike_times_s, epochs, dt_s)
    if len(counts_list) == 0:
        return _strong_failure("epochs shorter than one bin")
    # letter statistics: counts >1 per bin mean dt is coarse relative to ISIs
    all_counts = np.concatenate(counts_list)
    occupied = all_counts > 0
    K_max = int(all_counts.max()) if all_counts.size else 0
    multi_frac = (float((all_counts > 1).sum()) / occupied.sum()
                  if occupied.any() else 0.0)
    K_warn = bool(multi_frac > 0.01)
    base = dict(n_spikes=int(n_spikes), duration_s=float(duration_s),
                K_max=K_max, multi_spike_bin_frac=float(multi_frac),
                K_warn=K_warn)
    if n_spikes < 10:
        return _strong_failure(f"too few spikes (n={n_spikes})", **base)

    # word-length sweep: T = L*dt for L = 1..l_max
    if l_max is None:
        l_max = 25
    max_bins = max(c.size for c in counts_list)
    l_values = np.arange(1, min(l_max, max_bins) + 1)
    T_s = l_values * dt_s
    S_T = np.full(l_values.size, np.nan)
    S_T_naive = np.full(l_values.size, np.nan)
    ma_bits = np.full(l_values.size, np.nan)
    sampled_ok = np.zeros(l_values.size, dtype=bool)
    for i, L in enumerate(l_values):
        words = [_words_from_counts(c, L) for c in counts_list]
        words = np.vstack([w for w in words if w.shape[0] > 0]) \
            if any(w.shape[0] > 0 for w in words) else np.empty((0, L))
        n_words = words.shape[0]
        if n_words < min_words:
            continue
        ids = _word_ids(words)
        n_unique = int(ids.max()) + 1
        # Ns/R >= ~2 undersampling rule of thumb ([2], discussion of their Eq. 4)
        sampled_ok[i] = (n_words / n_unique) >= 2.0
        S_T[i], S_T_naive[i] = _size_extrapolated_entropy_bits(ids)
        ma_bits[i] = _ma_bound_bits(words, ids)

    # usable T ([1] p.199): estimate is unreliable once it falls below the Ma
    # bound ("crashes into" it); also require adequate word sampling per [2]
    usable = (np.isfinite(S_T) & np.isfinite(ma_bits)
              & (S_T >= ma_bits * (1 - 1e-9)) & sampled_ok)
    ma_bps_T = ma_bits / T_s
    diag = {"T_s": T_s, "S_T": S_T, "S_T_naive": S_T_naive,
            "ma_bps_T": ma_bps_T, "usable_T": usable, "dt_s": float(dt_s)}
    if usable.sum() < 3:
        res = _strong_failure("insufficient usable T (<3): undersampled",
                              **base)
        res.update(diag)
        res["summary"].update(base)
        return res

    # extensive-limit extrapolation, Eq. 6 of [1]:
    #   S(T,dt)/T = S(dt) + C(dt)/T + ...  -> linear in 1/T, intercept = rate
    x = 1.0 / T_s[usable]
    y = S_T[usable] / T_s[usable]
    if usable.sum() >= 4:
        coef, cov = np.polyfit(x, y, 1, cov=True)
        S_bps_se = float(np.sqrt(cov[1, 1]))
    else:
        coef = np.polyfit(x, y, 1)
        S_bps_se = np.nan
    S_bps = float(coef[1])
    if not np.isfinite(S_bps) or S_bps <= 0:
        res = _strong_failure("rate fit failed (nonpositive intercept)",
                              **base)
        res.update(diag)
        res["summary"].update(base)
        return res

    # derivative upper bound, Eq. 7 of [1]:
    #   [S(T+dt,dt) - S(T,dt)]/dt >= S(dt) for all T, tightening with T
    # Read out as the MEDIAN of the difference quotients over usable T (the
    # "broad plateau" of [1] p.199, +/-2.7% over 18<T<60 ms there): the strict
    # min lands on the largest-T difference, where the downward sampling bias
    # of S(T) corrupts the bound guarantee. Difference quotients between
    # consecutive usable T average adjacent bounds so remain valid bounds.
    u_idx = np.where(usable)[0]
    dS = np.diff(S_T[u_idx]) / np.diff(T_s[u_idx])
    dS = dS[dS > 0]
    plateau_bps = float(np.median(dS)) if dS.size else np.nan
    # Ma bound reported at the largest usable T, where it is tightest [1]
    ma_bps = float(ma_bps_T[u_idx[-1]])
    # consistency: ma <= S <= plateau within 2% tolerance for sampling noise
    ma_consistent = bool(np.isfinite(plateau_bps)
                         and S_bps >= ma_bps * 0.98
                         and S_bps <= plateau_bps * 1.02)
    bits_per_spike = (S_bps * duration_s / n_spikes) if n_spikes else np.nan

    summary = dict(base, S_bps=S_bps, S_bps_se=S_bps_se, S_bps_jk_se=np.nan,
                   S_bits_per_spike=float(bits_per_spike),
                   plateau_upper_bound_bps=plateau_bps,
                   ma_lower_bound_bps=ma_bps, ma_consistent=ma_consistent,
                   reason="ok")
    res = {"summary": summary, **summary, "fit_coef": coef}
    res.update(diag)
    return res


def strong_entropy_rate(spike_times_s, epochs, dt_s, n_jackknife=0,
                        l_max=None, min_words=16):
    """Shannon entropy rate S(dt) of a spike train (bits/s), direct method of
    Strong et al. 1998 [1]_.

    Pipeline (equation numbers refer to [1]_):

    1. bin spikes at resolution dt into count letters, per epoch
    2. sliding words of L letters (T = L*dt), L = 1..l_max
    3. naive word entropy (Eq. 1) extrapolated to infinite data size
       (Eq. 3; fractions N, N/2, N/4 per the QE convention of [2]_)
    4. keep T where the estimate stays above the Ma coincidence bound
       (Eq. 5, [3]_) and words are adequately sampled ([2]_)
    5. extrapolate S(T)/T vs 1/T to the extensive limit (Eq. 6);
       the intercept is S(dt) in bits/s, SE from the fit covariance
    6. report the Eq. 7 derivative upper bound ("plateau") and Ma lower
       bound as consistency checks (valid results satisfy Ma <= S <= plateau)

    Parameters
    ----------
    spike_times_s : numpy.ndarray
        Absolute spike times, in seconds.
    epochs : list of tuple
        ``(t_start, t_end)`` pairs in seconds; only spikes inside are
        analysed, and words never span epoch boundaries.
    dt_s : float
        Time resolution dt in seconds (e.g. 0.003 for 3 ms as in [1]_).
    n_jackknife : int, optional
        If > 0 and >= 2 epochs, run up to this many leave-one-epoch-out folds
        and report the jackknife SE of S(dt) ([4]_, their ref. 29).
    l_max : int, optional
        Maximum word length in letters, by default 25.
    min_words : int, optional
        Minimum word count required at a given T (quarters of the data must
        remain estimable for Eq. 3), by default 16.

    Returns
    -------
    dict
        ``'summary'`` with S_bps, S_bps_se, S_bps_jk_se, S_bits_per_spike,
        plateau/Ma bounds, consistency flags, spike counts, and ``'reason'``
        (all duplicated at the top level), plus diagnostics ``'T_s'``,
        ``'S_T'``, ``'S_T_naive'``, ``'ma_bps_T'``, ``'usable_T'``,
        ``'fit_coef'``, ``'dt_s'`` for :func:`plot_strong_diagnostic`. Never
        raises on sparse data: S_bps is NaN and ``'reason'`` explains why.

    References
    ----------
    .. [1] Strong et al. 1998, Phys. Rev. Lett. 80, 197.
    .. [2] Panzeri & Treves style quadratic-extrapolation convention.
    .. [3] Ma 1981 coincidence bound.
    .. [4] Resampling error bars, see refs. within Strong et al.
    """
    epochs = [tuple(e) for e in epochs]
    res = _strong_core(spike_times_s, epochs, dt_s, l_max, min_words)
    if n_jackknife and len(epochs) >= 2 and np.isfinite(res["S_bps"]):
        # leave-one-epoch-out jackknife; SE = sqrt((n-1)/n * sum (th_i - th)^2)
        n_folds = min(int(n_jackknife), len(epochs))
        thetas = []
        for k in range(n_folds):
            sub = [e for j, e in enumerate(epochs) if j != k]
            r_k = _strong_core(spike_times_s, sub, dt_s, l_max, min_words)
            if np.isfinite(r_k["S_bps"]):
                thetas.append(r_k["S_bps"])
        if len(thetas) >= 2:
            thetas = np.asarray(thetas)
            n = thetas.size
            jk_se = float(np.sqrt((n - 1) / n *
                                  np.sum((thetas - thetas.mean()) ** 2)))
            res["S_bps_jk_se"] = jk_se
            res["summary"]["S_bps_jk_se"] = jk_se
    return res


def plot_strong_diagnostic(res, ax=None, title=None):
    """Diagnostic plot for :func:`strong_entropy_rate`: S(T)/T vs 1/T.

    Shows the Eq. 6 linear extrapolation (cf. Strong et al. Fig. 3). Filled
    markers = usable T; open markers = T rejected by the Ma-bound / sampling
    criteria; dotted line = Ma lower bound at the largest usable T; dashed
    line = Eq. 7 plateau upper bound.

    Parameters
    ----------
    res : dict
        Output of :func:`strong_entropy_rate`.
    ax : matplotlib.axes.Axes, optional
        Axis to plot into; defaults to the current axis.
    title : str, optional
        Axis title.

    Returns
    -------
    matplotlib.axes.Axes
        The axis plotted into.
    """
    if ax is None:
        ax = plt.gca()
    T = np.asarray(res.get("T_s", []))
    S = np.asarray(res.get("S_T", []))
    if T.size == 0 or not np.isfinite(S).any():
        ax.text(0.5, 0.5, f"no estimate\n({res.get('reason', 'n/a')!r})",
                ha="center", va="center", transform=ax.transAxes)
        return ax
    usable = np.asarray(res.get("usable_T", np.zeros(T.size, dtype=bool)))
    ok = np.isfinite(S)
    inv_T = 1.0 / T
    m_use = ok & usable
    m_rej = ok & ~usable
    ax.plot(inv_T[m_use], S[m_use] / T[m_use], "o", color="k",
            label="usable T")
    if m_rej.any():
        ax.plot(inv_T[m_rej], S[m_rej] / T[m_rej], "o", mfc="white",
                color="k", label="rejected T")
    coef = res.get("fit_coef", None)
    if coef is not None:
        xf = np.linspace(0, inv_T[m_use].max() if m_use.any()
                         else inv_T.max(), 50)
        ax.plot(xf, np.polyval(coef, xf), "-", color="tab:red",
                label=f"Eq. 6 fit: S={res['S_bps']:.1f} bits/s")
        ax.plot(0, res["S_bps"], "*", color="tab:red", ms=12, zorder=5)
    if np.isfinite(res.get("ma_lower_bound_bps", np.nan)):
        ax.axhline(res["ma_lower_bound_bps"], ls=":", color="tab:blue",
                   label="Ma lower bound (Eq. 5)")
    if np.isfinite(res.get("plateau_upper_bound_bps", np.nan)):
        ax.axhline(res["plateau_upper_bound_bps"], ls="--", color="tab:green",
                   label="plateau upper bound (Eq. 7)")
    ax.set_xlabel(r"$1/T$  (1/s)")
    ax.set_ylabel(r"$S(T)/T$  (bits/s)")
    if title is not None:
        ax.set_title(title)
    ax.legend(fontsize=7)
    return ax

#% WORD MUTUAL INFORMATION (stimulus label vs spike words) %#
# Same letters/words and infinite-data (QE) correction as strong_entropy_rate
# above, applied to I(word; label) = H(word) - sum_k p_k H(word | label=k)
# with words pooled over many spike trains (e.g. all cells of a network state).
# Pooling makes the word distributions well sampled even when a single train
# is not; heterogeneity between trains then counts as noise.


def _word_codes(counts, L, base):
    """Integer code per sliding L-letter word (base-`base` digits); the
    integer twin of :func:`_words_from_counts`, avoiding (n, L) arrays."""
    n = counts.size
    if n < L:
        return np.empty(0, dtype=np.int64)
    code = np.zeros(n - L + 1, dtype=np.int64)
    for i in range(L):
        code = code * base + counts[i:n - L + 1 + i]
    return code


def _mi_from_joint_bits(joint):
    """Plug-in MI (bits) from a (labels x responses) count table."""
    joint = np.asarray(joint, dtype=float)
    N = joint.sum()
    p_lab = joint.sum(axis=1) / N
    h_cond = 0.0
    for k in np.where(p_lab > 0)[0]:
        p = joint[k][joint[k] > 0] / joint[k].sum()
        h_cond += p_lab[k] * float(-(p * np.log2(p)).sum())
    p = joint.sum(axis=0)
    p = p[p > 0] / N
    return float(-(p * np.log2(p)).sum()) - h_cond


def _qe_mi_bits(ids, lab, n_lab, rng, H_qe=None):
    """(plug-in, QE-corrected) MI in bits between word ids and labels. Each
    entropy is extrapolated on a random permutation of its words so the N/2,
    N/4 fractions mix trains and epochs. ``H_qe`` reuses a QE estimate of
    H(W), which does not depend on the labels."""
    R = int(ids.max()) + 1
    joint = np.bincount(lab.astype(np.int64) * R + ids,
                        minlength=n_lab * R).reshape(n_lab, R)
    n_k = joint.sum(axis=1)
    if H_qe is None:
        H_qe = _size_extrapolated_entropy_bits(rng.permutation(ids))[0]
    I_qe = H_qe
    by_lab = np.split(ids[np.argsort(lab, kind="stable")], np.cumsum(n_k)[:-1])
    for k in np.where(n_k > 0)[0]:
        I_qe -= (n_k[k] / ids.size) * \
            _size_extrapolated_entropy_bits(rng.permutation(by_lab[k]))[0]
    return _mi_from_joint_bits(joint), float(I_qe), joint, H_qe


def word_mutual_information(spike_trains, epochs, labels, dt_s=0.003,
                            l_max=25, n_shuffle=0, n_boot=0, rng=None,
                            l_min=1):
    """Mutual information (bits/word) between a stimulus label and spike
    words, pooled over spike trains, for word lengths T = L*dt, L = 1..l_max.

    Words are built exactly as in :func:`strong_entropy_rate` (count letters
    at resolution dt, sliding words that never span epoch boundaries). Each
    entropy in I = H(W) - sum_k p_k H(W | k) is extrapolated to infinite data
    size (Strong et al. 1998 Eq. 3; QE convention of Panzeri et al. 2007).

    QE does not remove all bias once long words are undersampled (many rare
    multi-spike words, e.g. from high-rate trains). The shuffle control
    (Panzeri et al. 2007) re-estimates I with the epoch labels permuted
    independently within each train, which keeps every train's own statistics
    but destroys the stimulus relation; ``I_qe - I_shuf`` is then the
    bias-subtracted MI, and T where ``I_qe`` does not clear the shuffle
    distribution should not be interpreted.

    Parameters
    ----------
    spike_trains : list of numpy.ndarray
        Spike times (s), one array per train (e.g. per cell).
    epochs : list of tuple
        ``(t_start, t_end)`` pairs (s), shared by all trains.
    labels : array-like
        Stimulus label per epoch (epochs with equal labels are pooled).
    dt_s : float, optional
        Letter resolution dt (s), by default 0.003 as in fig 2.
    l_max : int, optional
        Maximum word length in letters, by default 25 (capped so integer
        word codes cannot overflow).
    n_shuffle : int, optional
        Number of label shuffles per L for the bias control, by default 0.
    n_boot : int, optional
        If > 0, bootstrap over trains (resampling whole trains) at L = l_max
        and return the plug-in MI of each resample in ``'I_boot'``. Plug-in
        resamples carry extra bias from duplicated trains, so use their
        spread (not their level) for confidence intervals.
    rng : int or numpy.random.Generator, optional
        Seed for permutations, shuffles and the bootstrap.
    l_min : int, optional
        Shortest word length in letters, by default 1. Set ``l_min = l_max``
        to evaluate a single word length (e.g. per-train MI at T = l_max*dt).
        A single train needs several epochs per label for the shuffle
        control: with one epoch per label, permuting labels only renames
        rows of the joint table and ``I_shuf == I_qe``.

    Returns
    -------
    dict
        Arrays over L: ``'T_s'``, ``'I_qe'``, ``'I_naive'``, ``'I_shuf'``
        (mean QE MI over shuffles), ``'I_shuf_sd'``, ``'n_words'``,
        ``'Ns_over_R'`` (min over labels of words per unique word). Plus
        ``'I_boot'`` with shape (n_boot,).
    """
    rng = np.random.default_rng(rng)
    epochs = [tuple(e) for e in epochs]
    labels = np.asarray(labels)
    if labels.size != len(epochs):
        raise ValueError("need one label per epoch")
    _, lab_idx = np.unique(labels, return_inverse=True)
    n_lab = int(lab_idx.max()) + 1
    n_train, n_ep = len(spike_trains), len(epochs)

    # letters once per (train, epoch)
    counts = [[_epoch_bin_counts(st, [e], dt_s)[0][0] for e in epochs]
              for st in spike_trains]
    base = 1 + max(int(c.max()) for row in counts for c in row if c.size)
    # cap L so int64 word codes cannot overflow
    l_max = int(min(l_max, np.floor(62 / np.log2(base)) if base > 1 else l_max))
    l_values = np.arange(min(l_min, l_max), l_max + 1)
    out = {k: np.full(l_values.size, np.nan)
           for k in ("I_qe", "I_naive", "I_shuf", "I_shuf_sd", "n_words",
                     "Ns_over_R")}
    out["T_s"] = l_values * dt_s
    out["I_boot"] = np.array([])
    # label of each (train, epoch) block under each shuffle
    shuf_maps = [np.stack([rng.permutation(lab_idx) for _ in range(n_train)])
                 for _ in range(n_shuffle)]
    for i, L in enumerate(l_values):
        codes, blk = [], []
        for t, row in enumerate(counts):
            for e, c in enumerate(row):
                w = _word_codes(c, L, base)
                codes.append(w)
                blk.append(np.full(w.size, t * n_ep + e, dtype=np.int64))
        codes, blk = np.concatenate(codes), np.concatenate(blk)
        if codes.size == 0:
            break
        _, ids = np.unique(codes, return_inverse=True)
        trn, ep = blk // n_ep, blk % n_ep
        lab = lab_idx[ep]
        out["I_naive"][i], out["I_qe"][i], joint, H_qe = _qe_mi_bits(
            ids, lab, n_lab, rng)
        out["n_words"][i] = codes.size
        n_k = joint.sum(axis=1)
        out["Ns_over_R"][i] = float(min(n_k[k] / (joint[k] > 0).sum()
                                        for k in np.where(n_k > 0)[0]))
        if n_shuffle:
            shuf = [_qe_mi_bits(ids, m.ravel()[blk], n_lab, rng, H_qe)[1]
                    for m in shuf_maps]
            out["I_shuf"][i], out["I_shuf_sd"][i] = np.mean(shuf), np.std(shuf)

        if n_boot and L == l_values[-1]:
            from scipy import sparse
            # per-train joint tables, rows = train*n_lab + label
            R = joint.shape[1]
            per_train = sparse.csr_matrix(
                (np.ones(ids.size), (trn * n_lab + lab, ids)),
                shape=(n_train * n_lab, R))
            rows = np.arange(n_train * n_lab)
            boot = np.empty(n_boot)
            for b in range(n_boot):
                w = np.bincount(rng.integers(n_train, size=n_train),
                                minlength=n_train)
                A = sparse.csr_matrix((np.repeat(w, n_lab), (rows % n_lab, rows)),
                                      shape=(n_lab, n_train * n_lab))
                boot[b] = _mi_from_joint_bits((A @ per_train).toarray())
            out["I_boot"] = boot
    return out
