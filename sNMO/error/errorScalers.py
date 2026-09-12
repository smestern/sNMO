"""Error scalers for combining multi-objective error vectors into scalar losses.

Scalers follow a scikit-learn-like ``fit`` / ``transform`` / ``fit_transform``
interface. Each ``transform`` takes a candidate array of shape
``(n_candidates, n_features)`` and returns a per-candidate error array of shape
``(n_candidates,)``.
"""
from ..utils import *
from brian2 import *



class zErrorMetric():
    """Z-score error scaler.

    Z-scores candidate feature vectors (using statistics fit on a candidate
    batch) and scores them by squared error against the z-scored ground truth.

    Parameters
    ----------
    y : numpy.ndarray
        Ground-truth feature vector of shape ``(n_features,)``.
    shift : float, optional
        Constant added to z-scored values, by default 0.
    """
    def __init__(self, y, shift=0):
        self.mean = 0
        self.std = 0
        self.shift = shift
        self.y = y
    def fit(self, ar, axis=0):
        """Fit the scaler's mean and standard deviation from a candidate batch.

        Parameters
        ----------
        ar : numpy.ndarray
            Candidate feature array of shape ``(n_candidates, n_features)``.
        axis : int, optional
            Axis over which mean/std are computed, by default 0.
        """
        self.mean = np.nanmean(ar, axis=axis)
        self.std = np.std(ar, axis=axis)
        self.y_scaled = self._zscore(self.y)
        #scaled_ar
        #error =  np.apply_along_axis(compute_ae, 1, ar,  self.y)
    def _zscore(self, ar): 
        zscored = (ar - self.mean)/ self.std
        return self.shift + zscored
    def transform(self, ar):
        """Score candidates by mean squared error in z-scored space.

        Parameters
        ----------
        ar : numpy.ndarray
            Candidate feature array of shape ``(n_candidates, n_features)``.

        Returns
        -------
        numpy.ndarray
            Per-candidate error of shape ``(n_candidates,)``.
        """
        error =  np.apply_along_axis(compute_se, 1, self._zscore(ar),  self.y_scaled)
        return np.nanmean(error, axis=1)
    def fit_transform(self, ar):
        """Fit on ``ar`` then return its transformed errors.

        Parameters
        ----------
        ar : numpy.ndarray
            Candidate feature array of shape ``(n_candidates, n_features)``.

        Returns
        -------
        numpy.ndarray
            Per-candidate error of shape ``(n_candidates,)``.
        """
        self.fit(ar)
        error = self.transform(ar)
        return error

class weightedErrorMetric():
    """Weighted-sum error scaler.

    Computes squared error against a ground-truth vector, then combines the
    per-feature errors into a scalar via a weighted sum. Weights may be given
    per-feature, expanded from feature-range ``splits``, or inferred from a
    candidate batch.

    Parameters
    ----------
    y : numpy.ndarray, optional
        Ground-truth feature vector of shape ``(n_features,)``. If None,
        ``transform`` treats its input as precomputed errors.
    weights : list or numpy.ndarray, optional
        Per-feature weights, or per-split weights when ``splits`` is given.
        Defaults to uniform weights.
    splits : list of [int, int], optional
        ``[start, stop]`` index pairs partitioning the feature vector; each
        pair is assigned the corresponding entry of ``weights``.
    infer_weights : bool, optional
        If True, ``fit`` derives weights from column-mean errors of the
        candidate batch, by default False.
    """
    def __init__(self, y=None, weights=None, splits=None, infer_weights=False):
        self.y = y
        self.splits = splits
        self.infer_weights = infer_weights
        if weights is None:
            self._weights = np.full(y.shape[0], 1)
            self.weights = self._weights
        else:
            self._weights = weights
            self.weights = weights

        if self.splits is not None:
            self.weights = self._gen_weights_from_splits()

    def fit(self, ar, axis=0):
        """Optionally infer per-feature weights from a candidate batch.

        No-op unless the scaler was constructed with ``infer_weights=True``.

        Parameters
        ----------
        ar : numpy.ndarray
            Candidate feature array of shape ``(n_candidates, n_features)``.
        axis : int, optional
            Unused, by default 0.
        """
        if self.infer_weights:
            #compute col mean
            error =  np.sqrt(np.apply_along_axis(compute_se, 1, ar,  self.y))
            col_mean = np.nanmean(error, axis=0)
            #just scale everything to the last column?
            self.weights = col_mean / col_mean[-1]
        else:
            pass
    def _gen_weights_from_splits(self):
        out_weights = []
        for split, w in zip(self.splits, self._weights):
            len_split = np.int(split[1] - split[0])
            out_weights.append(np.full(len_split, w))
        return np.hstack(out_weights)
    def _weighted_sum(self, ar): 
        e_sum = []
        for col, w in zip(ar.T, self.weights):
            e_sum.append(col*w)
        e_sum = np.vstack(e_sum).T
        return np.sum(e_sum, axis=1)
    def transform(self, ar):
        """Score candidates by weighted sum of squared errors.

        Parameters
        ----------
        ar : numpy.ndarray
            Candidate feature array of shape ``(n_candidates, n_features)``,
            or precomputed per-feature errors when ``y`` is None.

        Returns
        -------
        numpy.ndarray
            Per-candidate weighted error of shape ``(n_candidates,)``.
        """
        if self.y is not None:
            error =  np.apply_along_axis(compute_se, 1, ar,  self.y)
        else:
            error = ar
        werror = self._weighted_sum(error)
        return werror
    def fit_transform(self, ar):
        """Fit on ``ar`` then return its transformed errors.

        Parameters
        ----------
        ar : numpy.ndarray
            Candidate feature array of shape ``(n_candidates, n_features)``.

        Returns
        -------
        numpy.ndarray
            Per-candidate weighted error of shape ``(n_candidates,)``.
        """
        self.fit(ar)
        error = self.transform(ar)
        return error

##TODO
class thresholdErrorMetric():
    """Threshold-based error scaler (not implemented).

    Intended to penalize candidates whose per-feature errors exceed given
    thresholds. Raises ``NotImplementedError`` on construction.
    """
    def __init__(self, y=None, thresholds=[None, None]):
        raise NotImplementedError
        self.y = y
    def fit(self):
        pass
    def transform(self, ar):
        #compute a poor mans mask?
        for col, thres in zip(ar.T, thresholds):
            if thres is not None:
                col[col>=thres] = 999
        return np.sum(ar, axis=1)

    def fit_transform(self, ):
        pass