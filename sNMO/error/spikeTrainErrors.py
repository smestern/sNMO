"""Spike-train distance metrics.

Mostly time-independent distances between spike trains based on their
inter-spike-interval (ISI) distributions: earth mover's / Wasserstein
distances (via POT), sliced Wasserstein, KDE overlap, and KS statistics.
Spike times are expected in seconds; ISIs are computed in ms internally.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from ..utils.spike_train_utils import *
from brian2 import *
from scipy import spatial
import ot
from functools import partial
import logging
import sys
from joblib import Parallel, delayed
from joblib import Memory as joblib_memory
logging.getLogger('matplotlib.font_manager').disabled = True
logging.getLogger('matplotlib.colorbar').disabled = True

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
#create a memory object to cache the results of the distance functions
joblib_mem = joblib_memory(location='.', verbose=0)


TEMPORAL_DIST_ALGO = 2 #give the default distance algorithm to use for temporal distances, 1 refers to computing the mean dist between each spike train individually
#2 refers to computing the mean dist between each time bin individually, and then taking the mean of the time bins

#% Distance functions %#
#Various Functions (and internal functions) to measure distances between spike trains
#mostly focused on time-indepedent distances

#% Earth Movers Distance %#

def emd_pdist_spk(spike_trains, nD=1, temporal=False, njobs=1, **kwargs):
    """Pairwise earth mover's distance between spike trains.

    Parameters
    ----------
    spike_trains : list of numpy.ndarray
        Spike trains, times in seconds.
    nD : int, optional
        Dimension of the joint ISI distribution, by default 1.
    temporal : bool, optional
        Use the temporally resolved EMD variant, by default False.
    njobs : int, optional
        Number of parallel jobs, by default 1.
    **kwargs
        Passed to :func:`emd_spk_isi_dist` or the internal ``ot.solve`` call.

    Returns
    -------
    numpy.ndarray
        Distance matrix of shape ``(n_trains, n_trains)``.
    """
    #this is the earth movers distance between all pairs of spike trains
    #this function takes a list of spike trains and returns the emd between all pairs of spike trains
    if TEMPORAL_DIST_ALGO ==  2 and temporal: #if we are using v2 algo we need to use the temporal version of the function
        return emd_pdist_spk_temporal(spike_trains, nD=nD, njobs=njobs, **kwargs)
    cdmat = np.zeros((len(spike_trains),len(spike_trains)))
    for i, st1 in enumerate(spike_trains):
        print(f"Computing EMD between spike train {i} and others", end="\r")
        if njobs > 1: #if we are using parallelization, we need to use the parallel version of the function
            cdmat[i,:] = Parallel(n_jobs=njobs)(delayed(emd_spk_isi_dist)(st1, st2, nD=nD, temporal=temporal, kwargs=kwargs) for st2 in spike_trains)
        else:
            for j, st2 in enumerate(spike_trains):
                logger.debug(f"Computing EMD between spike train {i} and {j}")
                if i==j:
                    cdmat[i,j] = 0
                else:
                    cdmat[i,j] = emd_spk_isi_dist(st1, st2, nD=nD, temporal=temporal, kwargs=kwargs)
    
    return cdmat

def emd_pdist_spk_temporal(spike_trains, nD=1, njobs=1, **kwargs):
    """Pairwise, temporally binned earth mover's distance between spike trains.

    Bins the spike trains in time, then computes the EMD between joint ISI
    distributions within each time bin.

    Parameters
    ----------
    spike_trains : list of numpy.ndarray
        Spike trains, times in seconds.
    nD : int, optional
        Dimension of the joint ISI distribution, by default 1.
    njobs : int, optional
        Number of parallel jobs, by default 1.
    **kwargs
        Passed to :func:`emd_spk_isi_dist`; ``tbin`` sets the time-bin width.

    Returns
    -------
    numpy.ndarray
        Distance matrix of shape ``(n_time_bins, n_trains, n_trains)``.
    """
    #this is the earth movers distance between all pairs of spike trains
    #this function takes a list of spike trains and returns the emd between all pairs of spike trains
    #this is the temporal version of the function, which bins the spike trains in time and then calculates the emd between the joint isi distributions
    tbin = kwargs.get('tbin', 1000) if 'tbin' in kwargs else 1
    t_bins = np.arange(np.min(np.hstack(spike_trains)), np.max(np.hstack(spike_trains))+tbin, tbin)
    cdmat = np.zeros((len(t_bins), len(spike_trains),len(spike_trains)))
    for k, _t in enumerate(t_bins):
        print(f"Computing EMD for time bin {k} of {len(t_bins)}", end="\r")
        for i, st1 in enumerate(spike_trains):
            lambda_func = lambda x: np.logical_and(x>=_t, x<_t+tbin)
            if njobs > 1:
                cdmat[k,i,:] = Parallel(n_jobs=njobs)(delayed(emd_spk_isi_dist)(st1[lambda_func(st1)], st2[lambda_func(st2)], nD=nD, temporal=False, kwargs=kwargs) for st2 in spike_trains)
            else:
                for j, st2 in enumerate(spike_trains):
                    cdmat[k,i,j] = emd_spk_isi_dist(st1[lambda_func(st1)], st2[lambda_func(st2)], nD=nD, temporal=False, kwargs=kwargs)
    return cdmat


def emd_spk_isi_dist(spike_train1, spike_train2, nD=1, temporal=False, empty_dist=1e6, kwargs={} ):
    """Earth mover's distance between the ISI distributions of two spike trains.

    Parameters
    ----------
    spike_train1 : numpy.ndarray
        First spike train, times in seconds.
    spike_train2 : numpy.ndarray
        Second spike train, times in seconds.
    nD : int, optional
        Dimension of the joint ISI distribution, by default 1.
    temporal : bool, optional
        Use the temporally resolved variant (nD >= 2 only), by default False.
    empty_dist : float or {'inf', 'nan', 'zero'}, optional
        Distance returned when either train has fewer than ``nD`` ISIs,
        by default 1e6.
    kwargs : dict, optional
        Passed to the underlying distance function (e.g. :func:`emd_isi`).

    Returns
    -------
    float
        Wasserstein distance between the two ISI distributions.
    """
    if nD == 1: #if we are in 1d, we can just use the emd function
        errorFunc = partial(emd_isi, **kwargs)
    elif nD >= 2: #if we are in 2d, we use the joint isi distribution
        if temporal:
            errorFunc = partial(temporal_isi_swasserstein_dd_v1, spk1=spike_train1*1000, spk2=spike_train2*1000, n=nD, **kwargs)
        else:
            errorFunc = partial(isi_wasserstein_dd, n=nD, **kwargs)
    else:
        raise NotImplementedError("nD not implemented")
     
    isi1 = np.diff(spike_train1)*1000
    isi2 = np.diff(spike_train2)*1000

    #we need to check if the isi trains are empty, if they are, we need to return a large distance
    if isi1.shape[0] < nD or isi2.shape[0] < nD:
        if isinstance(empty_dist, float):
            return empty_dist
        elif isinstance(empty_dist, str):
            if empty_dist == 'inf':
                return np.inf
            elif empty_dist == 'nan':
                return np.nan
            elif empty_dist == 'zero':
                return 0
            
            else:
                raise ValueError("empty_dist must be 'inf', 'nan', or an float")

    dist = errorFunc(isi1=isi1, isi2=isi2)
    return dist


def isi_swasserstein_2d(isi1, isi2, bin=28, log=True):
    """Sliced Wasserstein distance between two joint 2-D ISI distributions.

    .. deprecated:: 0.5
        Superseded by :func:`isi_wasserstein_dd`.

    Parameters
    ----------
    isi1 : numpy.ndarray
        First ISI train, in ms.
    isi2 : numpy.ndarray
        Second ISI train, in ms.
    bin : int, optional
        Number of bins per axis of the joint ISI histogram, by default 28.
    log : bool, optional
        Log10-transform the ISIs first, by default True.

    Returns
    -------
    float
        Sliced Wasserstein distance between the two distributions.
    """
    xbins = np.linspace(0,4,bin+1)
    ybins = np.linspace(0,4,bin+1)
    if log:
        isi1, isi2 = np.log10(isi1+1), np.log10(isi2+1)
    isi_corr1, isi_corr2 = build_n_train(isi1), build_n_train(isi2)
    hist1, _, _ = np.histogram2d(isi_corr1[:,0], isi_corr1[:,1], bins=(xbins, ybins))
    hist2, _, out_bins = np.histogram2d(isi_corr2[:,0], isi_corr2[:,1], bins=(xbins, ybins))
    #print(hist1.max())
    #print(hist2.max())
    
    if np.all(hist1==0):
        hist1 += 0.5
    if np.all(hist2==0):
        hist2 += 0.5
    hist1 /= hist1.sum()
    hist2 /= hist2.sum()
    dist = sliced_wasserstein(hist1, hist2, 500, bins=out_bins[:-1])
    return dist


def  isi_wasserstein_dd(isi1, isi2, n=2, bins=np.linspace(0,4,28), log=True, norm=True, hist=False, dist_metric='sqeuclidean', **kwargs):
    """Wasserstein distance between two n-D joint ISI distributions.

    Parameters
    ----------
    isi1 : numpy.ndarray
        First ISI train, in ms.
    isi2 : numpy.ndarray
        Second ISI train, in ms.
    n : int, optional
        Dimension of the joint ISI distribution, by default 2.
    bins : int or array-like, optional
        Number of bins, or explicit bin edges (in log10 ms when ``log``),
        by default ``np.linspace(0, 4, 28)``.
    log : bool, optional
        Log10-transform the ISIs first, by default True.
    norm : bool, optional
        Normalize the ground-cost matrix, by default True.
    hist : bool, optional
        Solve on binned histograms (``ot.solve``) instead of raw samples
        (``ot.solve_sample``), by default False.
    dist_metric : str, optional
        Ground metric for the cost matrix, by default 'sqeuclidean'.
    **kwargs
        Passed to ``ot.solve`` / ``ot.solve_sample``.

    Returns
    -------
    float
        Wasserstein distance between the two distributions.
    """
    if isinstance(bins, int):
        _bins = np.linspace(0,4,bins+1)
    elif isinstance(bins, list) or isinstance(bins, np.ndarray):
        _bins = bins
    else:
        raise ValueError("bins must be an int or a list or array of bin edges")
    
    if log: #if the user asks for log, we log transform the isi
        isi1, isi2 = np.log10(isi1+1), np.log10(isi2+1)

    isi_corr1, isi_corr2 = build_n_train(isi1, n=n), build_n_train(isi2, n=n) #build the nD isi trains

    if hist:
        bins = [_bins for i in range(isi_corr1.shape[1])]
        hist1, _= np.histogramdd(isi_corr1, bins=bins)
        hist2, out_bins = np.histogramdd(isi_corr2, bins=bins)
        if np.all(hist1==0):
            hist1 += 0.5
        if np.all(hist2==0):
            hist2 += 0.5
        hist1 /= hist1.sum()
        hist2 /= hist2.sum()
        
        #we need to calc the distance between the two distributions
        #on a nD grid, unfortunately ot.dist only works for 2d, so we need to flatten the distributions
        #and then reshape them back to the original shape
        #we also need to calc the distance matrix between the bins
        m_dist = ot_dist_from_bins(out_bins, dist_metric=dist_metric)
        if norm:
            m_dist /= m_dist.sum()
        ot_dist = ot.solve(m_dist, hist1.flatten(), hist2.flatten(), **kwargs)
        dist = ot_dist.value
    else:
        ot_dist = ot.solve_sample(isi_corr1, isi_corr2, **kwargs)
        dist = ot_dist.value
    return dist

def temporal_isi_swasserstein_dd_v1(spk1, spk2, isi1, isi2, n=2, tbin=1000, bins=np.linspace(0,4,28), 
                                 log=True, norm=True, hist=False, sliced=True, dist_metric='sqeuclidean', **kwargs):
    """Temporally resolved Wasserstein distance between two spike trains.

    Bins the spike trains in time, builds the joint ISI distribution per time
    bin, computes the Wasserstein distance per bin, and returns the mean.

    Parameters
    ----------
    spk1 : numpy.ndarray
        First spike train, in ms.
    spk2 : numpy.ndarray
        Second spike train, in ms.
    isi1 : numpy.ndarray
        First ISI train, in ms.
    isi2 : numpy.ndarray
        Second ISI train, in ms.
    n : int, optional
        Dimension of the joint ISI distribution, by default 2.
    tbin : float, optional
        Temporal bin size in ms, by default 1000.
    bins : int or array-like, optional
        Number of bins, or explicit bin edges of the joint ISI histogram.
    log : bool, optional
        Log10-transform the ISIs first, by default True.
    norm : bool, optional
        Normalize the ground-cost matrix, by default True.
    hist : bool, optional
        Solve on binned histograms instead of raw samples, by default False.
    sliced : bool, optional
        Compute per-time-bin distances and average them, rather than solving
        jointly across time and ISI space, by default True.
    dist_metric : str, optional
        Ground metric for the cost matrix, by default 'sqeuclidean'.
    **kwargs
        Passed to ``ot.solve`` / ``ot.solve_sample``.

    Returns
    -------
    float
        Mean Wasserstein distance across time bins.
    """
    t_bins = np.arange(np.min(np.hstack((spk1, spk2))), np.max(np.hstack((spk1, spk2)))+tbin, tbin)
    if isinstance(bins, int):
        _bins = np.linspace(0,4,bins+1)
    elif isinstance(bins, list) or isinstance(bins, np.ndarray):
        _bins = bins
    else:
        raise ValueError("bins must be an int or a list or array of bin edges")
    full_bins = [t_bins, *[_bins for i in range(n)]]
    if log:
        isi1, isi2 = np.log10(isi1 + 1), np.log10(isi2 + 1)
    isi_corr1, isi_corr2 = build_n_train(isi1, n=2), build_n_train(isi2,n=2)
    if sliced:
        dist = np.zeros(len(t_bins)-1)
        for i in range(len(t_bins)-1):
            logger.debug(f"Computing EMD for time bin {i} of {len(t_bins)-1}")
            dist[i] = _inner_solve_EMD(isi_corr1[(spk1[:-n]>=t_bins[i]) & (spk1[:-n]<t_bins[i+1]),:], isi_corr2[(spk2[:-n]>=t_bins[i]) & (spk2[:-n]<t_bins[i+1]),:],  full_bins[1:], dist_metric, norm, hist, kwargs)
        dist = np.mean(dist)
    else:
        #stack the abs spike times back on to the isi, #paddding with 0s
        isi_corr1 = np.hstack((spk1[:-n].reshape(-1, 1), isi_corr1))
        isi_corr2 = np.hstack((spk2[:-n].reshape(-1, 1), isi_corr2))
        #likely need to do some reshaping here, often we run out of memory
        dist = _inner_solve_EMD(isi_corr1, isi_corr2, full_bins, dist_metric, norm, hist, kwargs) #try to solve across time and space
    return dist

def _inner_solve_EMD(isi_corr1, isi_corr2, bins, dist_metric, norm, hist, kwargs):
    if hist:
        hist1, _ = np.histogramdd(isi_corr1, bins=bins)
        hist2, out_bins = np.histogramdd(isi_corr2, bins=bins)
        if np.all(hist1==0):
            hist1 += 0.5
        if np.all(hist2==0):
            hist2 += 0.5
        hist1 /= hist1.sum()
        hist2 /= hist2.sum()
        
        #we need to calc the distance between the two distributions
        #on a nD grid, unfortunately ot.dist only works for 2d, so we need to flatten the distributions
        #and then reshape them back to the original shape
        #we also need to calc the distance matrix between the bins
        m_dist = ot_dist_from_bins(out_bins, dist_metric=dist_metric)
        if norm:
            m_dist /= m_dist.sum()
        ot_dist = ot.solve(m_dist, hist1.flatten(), hist2.flatten(), **kwargs)
        dist = ot_dist.value
    else:
        ot_dist = ot.solve_sample(isi_corr1, isi_corr2, **kwargs)
        dist = ot_dist.value
    return dist

def biemd(isi1, isi2, lower=11, upper=200):
    """Bimodal EMD: sum of EMDs over the burst and tonic parts of the ISI distribution.

    Parameters
    ----------
    isi1 : numpy.ndarray
        First ISI train, in ms.
    isi2 : numpy.ndarray
        Second ISI train, in ms.
    lower : float, optional
        Upper ISI cutoff (ms) of the burst component, by default 11.
    upper : float, optional
        Lower ISI cutoff (ms) of the tonic component, by default 200.

    Returns
    -------
    float
        Sum of the burst-component and tonic-component EMDs.
    """
    #lower emd 
    lisi1 = isi1[isi1<=lower]
    lisi2 = isi2[isi2<=lower]
    lower_dist = emd_isi(lisi1, lisi2)
    #upper emd
    uisi1 = isi1[isi1>=upper]
    uisi2 = isi2[isi2>=upper]
    upper_dist = emd_isi(uisi1, uisi2)
    return lower_dist+upper_dist

#this is the sliced wasserstein distance for 2d distributions, can be superseded by the ot version
def sliced_wasserstein(X, Y, num_proj=500, bins=None):
    """Sliced Wasserstein (EMD) distance between two n-D histograms.

    Implementation of the (non-generalized) sliced Wasserstein distance as
    described in https://arxiv.org/abs/1902.00434. Adapted from a Stack
    Exchange answer by user Dougal
    (https://stats.stackexchange.com/questions/404775).

    Parameters
    ----------
    X : numpy.ndarray
        2-D (or n-D) histogram normalized to sum to one.
    Y : numpy.ndarray
        2-D (or n-D) histogram normalized to sum to one.
    num_proj : int, optional
        Number of random projections averaged over, by default 500.
    bins : numpy.ndarray, optional
        Bin positions used as 1-D support; defaults to ``np.arange(dim)``.

    Returns
    -------
    float
        Mean EMD across projections.
    """
     #% Implementation of the (non-generalized) sliced wasserstein (EMD) for 2d distributions as described here: https://arxiv.org/abs/1902.00434 %#
    # X and Y should be a 2d histogram 
    # Code adapted from stackoverflow user: Dougal - https://stats.stackexchange.com/questions/404775/calculate-earth-movers-distance-for-two-grayscale-images
    dim = X.shape[1]
    if bins is None:
        bins = np.arange(dim)
    ests = []
    for x in range(num_proj):
        # sample uniformly from the unit sphere
        dir = np.random.rand(dim)
        dir /= np.linalg.norm(dir)

        # project the data
        X_proj = X @ dir
        Y_proj = Y @ dir

        # compute 1d wasserstein
        ests.append(stats.wasserstein_distance(bins, bins, X_proj, Y_proj))
    return np.mean(ests)


@joblib_mem.cache
def flatten_coords(bins):
    #bins will be a list of bin edges, with possibly different bin sizes and array lengths. we need to generate a list of all coords
    grid = np.meshgrid(*bins)
    coords = np.vstack([x.flatten() for x in grid]).T
    return coords

@joblib_mem.cache
def ot_dist_from_bins(bins, dist_metric='sqeuclidean'):
    #essentially a wrapper for the ot.dist function, just so we can cache the results
    #bins will be a list of bin edges, with possibly different bin sizes and array lengths. we need to generate a list of all coords
    bins = tuple(tuple(x[:-1]) for x in bins)
    coords = flatten_coords(bins).astype(np.float32)
    m_dist = ot.dist(coords, metric=dist_metric)
    return m_dist


def isi_hist(isi1, bins=np.logspace(0,4)):
    """Normalized ISI histogram.

    Parameters
    ----------
    isi1 : numpy.ndarray
        ISI train, in ms.
    bins : numpy.ndarray, optional
        Histogram bin edges, by default ``np.logspace(0, 4)``.

    Returns
    -------
    numpy.ndarray
        Histogram normalized to sum to one (small constant if empty).
    """
    hisi1 = np.histogram(isi1, bins, density=False)[0].astype(np.float64)
    hisi1 /= hisi1.sum()
    if np.all(hisi1==0):
        hisi1 += 1e-6
    return hisi1

def emd_isi(isi1,isi2, bins=np.logspace(0,4)):
    """1-D earth mover's distance between two ISI histograms.

    Parameters
    ----------
    isi1 : numpy.ndarray
        First ISI train, in ms.
    isi2 : numpy.ndarray
        Second ISI train, in ms.
    bins : numpy.ndarray, optional
        Histogram bin edges, by default ``np.logspace(0, 4)``.

    Returns
    -------
    float
        Wasserstein distance between the normalized ISI histograms.
    """
    hisi1 = np.histogram(isi1, bins, density=False)[0].astype(np.float64)
    hisi2 = np.histogram(isi2, bins, density=False)[0].astype(np.float64)
    hisi1 /= hisi1.sum()
    hisi2 /= hisi2.sum()
    hisi1 = np.nan_to_num(hisi1, nan=1e-6)
    hisi2 = np.nan_to_num(hisi2, nan=1e-6)
    if np.all(hisi1==0):
        hisi1 += 1e-6
    if np.all(hisi2==0):
        hisi2 += 1e-6
    
    hisi1 = np.nan_to_num(hisi1, nan=1e-6)
    dist = stats.wasserstein_distance(np.arange(hisi1.shape[0]), np.arange(hisi1.shape[0]), hisi1, hisi2)
    return dist

def emd_isi_hist(isihist1, isihist2):
    """1-D earth mover's distance between two precomputed ISI histograms.

    Parameters
    ----------
    isihist1 : numpy.ndarray
        First normalized ISI histogram.
    isihist2 : numpy.ndarray
        Second normalized ISI histogram.

    Returns
    -------
    float
        Wasserstein distance between the histograms.
    """
    if np.all(isihist1==0):
        isihist1 += 1e-6
    if np.all(isihist2==0):
        isihist2 += 1e-6
    dist = stats.wasserstein_distance(np.arange(len(isihist1)), np.arange(len(isihist2)), isihist1, isihist2)
    return dist

#% Other Distance Functions %#

def kde_dist(kde1, kde2):
    """Inverse normalized overlap between two kernel density estimates.

    Parameters
    ----------
    kde1 : sequence of scipy.stats.gaussian_kde
        First KDE, wrapped in a length-1 sequence.
    kde2 : sequence of scipy.stats.gaussian_kde
        Second KDE, wrapped in a length-1 sequence.

    Returns
    -------
    float
        Inverse of the overlap integral normalized by self-overlaps; larger
        means more dissimilar.
    """
    dist = kde1[0].integrate_kde(kde2[0])
    norm2 = kde2[0].integrate_kde(kde2[0])
    norm1 = kde1[0].integrate_kde(kde1[0])
    dist = 1/(dist/ (norm1+norm2))
    return dist

def pdist_kde(list_kde):
    """Condensed pairwise :func:`kde_dist` matrix over a list of KDEs.

    Parameters
    ----------
    list_kde : list
        KDE objects to compare.

    Returns
    -------
    numpy.ndarray
        Condensed distance matrix (as from ``scipy.spatial.distance.pdist``).
    """
    ar_kde = np.vstack(list_kde)
    cd_mat = spatial.distance.pdist(ar_kde, kde_dist)
    return cd_mat

def isi_kde_dist(isi1, isi2):
    """KDE-overlap distance between the joint 2-D ISI distributions of two trains.

    Parameters
    ----------
    isi1 : numpy.ndarray
        First ISI train, in ms.
    isi2 : numpy.ndarray
        Second ISI train, in ms.

    Returns
    -------
    float
        :func:`kde_dist` between KDEs of the 2-D ISI trains.
    """
    #turn to 2d train
    isi_corr1, isi_corr2 = build_n_train(isi1), build_n_train(isi2)
    #build kdes
    kde1, kde2 = build_kde(isi_corr1), build_kde(isi_corr2)

    dist = kde_dist([kde1], [kde2])

    return dist

def ks_isi(isi1, isi2):
    """Two-sample Kolmogorov-Smirnov statistic between two ISI distributions.

    Parameters
    ----------
    isi1 : numpy.ndarray
        First ISI train, in ms.
    isi2 : numpy.ndarray
        Second ISI train, in ms.

    Returns
    -------
    float
        KS statistic.
    """
    dist = stats.ks_2samp(isi1, isi2)[0]
    return dist


def enforce_no_burst(isi, threshold, print_index=False):
    """Penalty term that discourages bursting.

    Computes the burst index (fraction of ISIs <= 8 ms) and inflates it
    1000-fold when it exceeds ``threshold``.

    Parameters
    ----------
    isi : numpy.ndarray
        ISI train, in ms.
    threshold : float
        Maximum tolerated burst index.
    print_index : bool, optional
        Print the burst index, by default False.

    Returns
    -------
    float
        Burst index, scaled by 1000 if above threshold.
    """
    burst_count = len(isi[isi<=8])
    overallsize = len(isi)
    burst_index = burst_count/overallsize
    if print_index:
        print(burst_index)
    if burst_index > threshold:
        return burst_index * 1000
    else:
        return burst_index

def enforce_burst(isi, threshold, print_index=False):
    """Penalty term that encourages bursting.

    Computes the burst index (fraction of ISIs <= 8 ms) and returns its
    inverse, inflated 1000-fold when the index falls below ``threshold``.

    Parameters
    ----------
    isi : numpy.ndarray
        ISI train, in ms.
    threshold : float
        Minimum desired burst index.
    print_index : bool, optional
        Print the burst index, by default False.

    Returns
    -------
    float
        Inverse burst index, scaled by 1000 if below threshold.
    """
    burst_count = len(isi[isi<=8])
    overallsize = len(isi)
    burst_index = burst_count/overallsize
    if print_index:
        print(burst_index)
    if burst_index < threshold:
        return (1/(burst_index + 1e-4)) * 1000
    else:
        return (1/(burst_index + 1e-4))



#TODO add the other distance functions
def emd_pdist_isi(isi_trains, nD=1, temporal=False, **kwargs):
    """Pairwise EMD between ISI trains (not implemented)."""
    pass

def emd_pdist_isi_hist(isi_hists, nD=1, temporal=False, **kwargs):
    """Pairwise earth mover's distance between precomputed ISI histograms.

    Parameters
    ----------
    isi_hists : list of numpy.ndarray
        Normalized ISI histograms.
    nD : int, optional
        Unused, by default 1.
    temporal : bool, optional
        Unused, by default False.
    **kwargs
        Unused.

    Returns
    -------
    numpy.ndarray
        Distance matrix of shape ``(n_hists, n_hists)``.
    """
    #this is the earth movers distance between all pairs of precomputed isi histograms
    #this function takes a list of isi histograms and returns the emd between all pairs of isi histograms
    cdmat = np.zeros((len(isi_hists),len(isi_hists)))
    for i, st1 in enumerate(isi_hists):
        for j, st2 in enumerate(isi_hists):
            logger.debug(f"Computing EMD between isi hist {i} and {j}")
            if i==j:
                cdmat[i,j] = 0
            else:
                cdmat[i,j] = emd_isi_hist(st1, st2)
    return cdmat

