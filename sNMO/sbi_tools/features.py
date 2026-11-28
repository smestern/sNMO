"""Summary features shared by simulations and recordings.

Simulated and recorded sweeps are both wrapped as a :class:`SweepBatch` (one
protocol sweep for N neurons) and go through the same :class:`FeatureSet`, so
the observation ``x_o`` of a real cell is computed by exactly the code that
produced the training data. Windows are defined relative to the protocol's
onset/offset, never as hard-coded seconds.

Feature sets live in a registry. A plugin module can register its own set on
import and be selected with ``get_feature_set(name, module="pkg.mod")``::

    from sNMO.sbi_tools.features import register_feature_set

    @register_feature_set("my_set", names=lambda protocol, **kw: ["a", "b"])
    def my_set(batches, protocol, **kw):
        ...  # return an (N, 2) array
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Callable

import numpy as np

__all__ = ["SweepBatch", "FeatureSet", "register_feature_set", "get_feature_set", "list_feature_sets",
           "unregister_feature_set", "standard_features", "legacy_features", "compute_observation",
           "batches_from_aligned"]

_EPS_T = 1e-9


# ----------------------------------------------------------------------
# Data container
# ----------------------------------------------------------------------

@dataclass
class SweepBatch:
    """One protocol sweep for N neurons.

    Attributes
    ----------
    t : (T,) seconds
    v : (N, T) output trace in raw output units (mV for built-in models)
    i : (T,) injected current in input units
    spike_i : (K,) int neuron index of each spike
    spike_t : (K,) spike time in seconds
    """

    t: np.ndarray
    v: np.ndarray
    i: np.ndarray
    spike_i: np.ndarray
    spike_t: np.ndarray

    def __post_init__(self):
        self.t = np.asarray(self.t, dtype=float).reshape(-1)
        self.v = np.atleast_2d(np.asarray(self.v, dtype=float))
        self.i = np.asarray(self.i, dtype=float).reshape(-1)
        self.spike_i = np.asarray(self.spike_i, dtype=np.int64).reshape(-1)
        self.spike_t = np.asarray(self.spike_t, dtype=float).reshape(-1)
        if self.v.shape[1] != self.t.shape[0]:
            raise ValueError(f"v has {self.v.shape[1]} samples but t has {self.t.shape[0]}")
        if self.spike_i.shape != self.spike_t.shape:
            raise ValueError("spike_i and spike_t must have the same length")

    @property
    def n(self):
        return self.v.shape[0]

    @property
    def dt_ms(self):
        return float(self.t[1] - self.t[0]) * 1000.0 if len(self.t) > 1 else np.nan

    @classmethod
    def from_monitors(cls, spike_monitor, state_monitor, current, output_var="v", output_unit=None):
        """Wrap Brian2 SpikeMonitor/StateMonitor output (spike times in seconds)."""
        from brian2 import mV, second
        unit = mV if output_unit is None else output_unit
        t = np.asarray(state_monitor.t[:] / second)
        v = np.asarray(getattr(state_monitor, output_var)[:] / unit)
        si = np.asarray(spike_monitor.i[:])
        st = np.asarray(spike_monitor.t[:] / second)
        return cls(t=t, v=v, i=np.asarray(current, dtype=float).reshape(-1)[: len(t)], spike_i=si, spike_t=st)

    @classmethod
    def from_recording(cls, t, v, i, spike_times):
        """One recorded sweep as an N=1 batch."""
        st = np.asarray([] if spike_times is None else spike_times, dtype=float).reshape(-1)
        return cls(t=t, v=np.asarray(v, dtype=float).reshape(1, -1), i=i, spike_i=np.zeros(len(st), dtype=np.int64),
                   spike_t=st)

    def spike_trains(self):
        order = np.argsort(self.spike_t, kind="stable")
        si, st = self.spike_i[order], self.spike_t[order]
        return [st[si == k] for k in range(self.n)]

    def select(self, neurons):
        """Sub-batch for the given neuron indices (renumbered 0..len-1)."""
        neurons = np.asarray(neurons, dtype=np.int64).reshape(-1)
        remap = -np.ones(self.n, dtype=np.int64)
        remap[neurons] = np.arange(len(neurons))
        keep = remap[self.spike_i] >= 0
        return SweepBatch(t=self.t, v=self.v[neurons], i=self.i, spike_i=remap[self.spike_i[keep]],
                          spike_t=self.spike_t[keep])


# ----------------------------------------------------------------------
# Registry
# ----------------------------------------------------------------------

@dataclass
class FeatureSet:
    """A named feature function plus its feature names.

    ``fn(batches, protocol, **kwargs) -> (N, F)``; ``names`` is a list or
    ``names(protocol, **kwargs) -> list[str]``.
    """

    name: str
    fn: Callable
    names: object = None
    description: str = ""

    def feature_names(self, protocol, **kwargs):
        if self.names is None:
            return None
        if callable(self.names):
            return list(self.names(protocol, **kwargs))
        return list(self.names)

    def compute(self, batches, protocol, **kwargs):
        if len(batches) != protocol.n_sweeps:
            raise ValueError(f"{self.name}: got {len(batches)} sweep batches, protocol has {protocol.n_sweeps}")
        x = np.asarray(self.fn(batches, protocol, **kwargs), dtype=float)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        names = self.feature_names(protocol, **kwargs)
        if names is not None and x.shape[1] != len(names):
            raise ValueError(f"{self.name}: produced {x.shape[1]} features but declares {len(names)} names")
        if x.shape[0] != batches[0].n:
            raise ValueError(f"{self.name}: produced {x.shape[0]} rows for {batches[0].n} neurons")
        return x

    def __call__(self, batches, protocol, **kwargs):
        return self.compute(batches, protocol, **kwargs)


_REGISTRY: dict = {}


def register_feature_set(name, fn=None, *, names=None, description="", overwrite=False):
    """Register a feature function; usable directly or as a decorator."""
    def _do(f):
        if name in _REGISTRY and not overwrite:
            raise ValueError(f"Feature set {name!r} is already registered (pass overwrite=True to replace it)")
        _REGISTRY[name] = FeatureSet(name=name, fn=f, names=names, description=description or (f.__doc__ or "").strip()
                                     .split("\n")[0])
        return f
    if fn is None:
        return _do
    _do(fn)
    return _REGISTRY[name]


def unregister_feature_set(name):
    _REGISTRY.pop(name, None)


def get_feature_set(name, module=None):
    """Look up a registered set; ``module`` is imported first so a plugin can register itself."""
    if isinstance(name, FeatureSet):
        return name
    if module:
        importlib.import_module(module)
    if name not in _REGISTRY:
        hint = "" if module else " (pass module='pkg.mod' if it is defined in a plugin)"
        raise KeyError(f"Unknown feature set {name!r}; registered: {sorted(_REGISTRY)}{hint}")
    return _REGISTRY[name]


def list_feature_sets():
    """``{name: description}`` of registered feature sets."""
    return {k: v.description for k, v in sorted(_REGISTRY.items())}


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------

def _idx(t, x):
    """First index with t >= x (float tolerant)."""
    return int(np.searchsorted(t, x - _EPS_T, side="left"))


def _amp_labels(protocol):
    labels = [f"{a:g}" for a in protocol.amplitudes]
    if len(set(labels)) != len(labels):
        seen = {}
        out = []
        for lab in labels:
            seen[lab] = seen.get(lab, 0) + 1
            out.append(lab if seen[lab] == 1 else f"{lab}#{seen[lab]}")
        labels = out
    return labels


def _smooth_window(v, a, z, k):
    """Uniform (moving-average) smoothing of ``v[:, a:z]`` with a k-sample kernel.

    Only the window itself is filtered (``mode='nearest'`` at its edges), so
    samples from before the onset or after the offset never leak into
    step-window features.
    """
    if k <= 1:
        return v[:, a:z]
    from scipy.ndimage import uniform_filter1d
    return uniform_filter1d(v[:, a:z], size=k, axis=1, mode="nearest")


def _spike_stats(batch, start, stop):
    """Per-neuron count, first and last spike time inside [start, stop)."""
    n = batch.n
    m = (batch.spike_t >= start - _EPS_T) & (batch.spike_t < stop - _EPS_T)
    si = batch.spike_i[m]
    st = batch.spike_t[m]
    cnt = np.bincount(si, minlength=n)[:n].astype(float)
    first = np.full(n, np.inf)
    last = np.full(n, -np.inf)
    if len(si):
        np.minimum.at(first, si, st)
        np.maximum.at(last, si, st)
    return cnt, first, last


# ----------------------------------------------------------------------
# "standard" feature set
# ----------------------------------------------------------------------

def _standard_names(protocol, **kwargs):
    labels = _amp_labels(protocol)
    sub = [labels[s] for s in protocol.subthreshold]
    return ([f"rate[{a}]" for a in labels] + [f"isi[{a}]" for a in labels] + ["rmp"]
            + [f"vsteady[{a}]" for a in sub] + [f"vmin[{a}]" for a in sub])


@register_feature_set("standard", names=_standard_names)
def standard_features(batches, protocol, *, rmp_window=0.1, steady_window=0.2, smooth_ms=1.0):
    """Rate and mean ISI per sweep, RMP, steady-state and minimum V of the subthreshold sweeps.

    Layout ``[rate x S, isi x S, rmp, vsteady x S_sub, vmin x S_sub]``:

    * rate (Hz): spikes in [onset, offset) / step duration.
    * isi (ms): mean ISI in [onset, offset) = (last - first) / (n - 1); 0 if n < 2.
    * rmp: mean V over [onset - rmp_window, onset), averaged over sweeps.
    * vsteady: mean smoothed V over [offset - steady_window, offset).
    * vmin: min smoothed V over [onset, offset).

    Smoothing is a ``smooth_ms`` moving average, applied to sims and data alike.
    """
    on, off = protocol.onset, protocol.offset
    step = off - on
    n = batches[0].n
    S = len(batches)
    rate = np.zeros((n, S))
    isi = np.zeros((n, S))
    rmp = np.zeros(n)
    for s, b in enumerate(batches):
        if b.n != n:
            raise ValueError("All sweep batches must have the same number of neurons")
        cnt, first, last = _spike_stats(b, on, off)
        rate[:, s] = cnt / step
        with np.errstate(invalid="ignore"):
            isi[:, s] = np.where(cnt > 1, (last - first) / np.maximum(cnt - 1.0, 1.0) * 1000.0, 0.0)
        a, z = _idx(b.t, on - rmp_window), _idx(b.t, on)
        if z <= a:
            raise ValueError(f"RMP window [{on - rmp_window:g}, {on:g}) s is empty")
        rmp += b.v[:, a:z].mean(axis=1)
    rmp /= S
    vsteady, vmin = [], []
    for s in protocol.subthreshold:
        b = batches[s]
        k = max(1, int(round(smooth_ms / b.dt_ms))) if smooth_ms else 1
        a_on, z_off = _idx(b.t, on), _idx(b.t, off)
        a_st = _idx(b.t, max(on, off - steady_window))
        win = _smooth_window(b.v, a_on, z_off, k)
        vsteady.append(win[:, a_st - a_on:].mean(axis=1))
        vmin.append(win.min(axis=1))
    cols = [rate, isi, rmp[:, None]]
    if vsteady:
        cols += [np.column_stack(vsteady), np.column_stack(vmin)]
    return np.hstack(cols)


# ----------------------------------------------------------------------
# "legacy" feature set (bit-compatible with objectives.build_feature_curve)
# ----------------------------------------------------------------------

def _legacy_names(protocol, **kwargs):
    labels = _amp_labels(protocol)
    sub = [labels[s] for s in protocol.subthreshold]
    return ([f"rate[{a}]" for a in labels] + [f"isi[{a}]" for a in labels] + ["rmp"]
            + [f"steady_hyp[{a}]" for a in sub] + [f"min_stim[{a}]" for a in sub])


@register_feature_set("legacy", names=_legacy_names)
def legacy_features(batches, protocol, *, strt=0.2, end=1.2, run_time=None):
    """Re-implementation of ``objectives.build_feature_curve`` on SweepBatches.

    Spike count over the whole sweep / ``run_time`` (default: protocol
    duration), mean ISI in ms (0 if fewer than 2 spikes), RMP via
    ``compute_rmp``, ``compute_steady_hyp`` and ``compute_min_stim(strt, end)``
    on the subthreshold sweeps. Kept as a regression oracle and to reuse old
    ``*_theta_ds.npy`` / ``*_res_ds.npy`` simulations with ``--from-sims``.
    """
    from ..utils.snm_utils import compute_min_stim, compute_rmp, compute_steady_hyp

    run_time = protocol.duration if run_time is None else run_time
    n = batches[0].n
    sub = set(protocol.subthreshold)
    counts = np.zeros((n, len(batches)))
    isis = np.zeros((n, len(batches)))
    rmps = np.zeros((n, len(batches)))
    steady = [[] for _ in range(n)]
    mins = [[] for _ in range(n)]
    for s, b in enumerate(batches):
        trains = b.spike_trains()
        cur = b.i.reshape(1, -1)
        for p in range(n):
            sp_ms = trains[p] * 1000.0
            counts[p, s] = len(sp_ms)
            isis[p, s] = np.nanmean(np.diff(sp_ms)) if len(sp_ms) > 1 else 0
            trace = b.v[p]
            rmps[p, s] = compute_rmp(trace.reshape(1, -1), cur)
            if s in sub:
                steady[p].append(compute_steady_hyp(trace.reshape(1, -1), cur))
                mins[p].append(compute_min_stim(trace, b.t, strt=strt, end=end))
    rmp = np.nanmean(rmps, axis=1, keepdims=True)
    cols = [counts / run_time, isis, rmp]
    if sub:
        cols += [np.array(steady), np.array(mins)]
    return np.hstack(cols)


# ----------------------------------------------------------------------
# Observations from recordings
# ----------------------------------------------------------------------

def batches_from_aligned(aligned, protocol, use_protocol_current=True):
    """One N=1 SweepBatch per protocol sweep from an :class:`AlignedRecording`."""
    out = []
    for s in range(protocol.n_sweeps):
        cur = protocol.currents[s] if use_protocol_current else aligned.i[s]
        sp = None if aligned.spike_times is None else aligned.spike_times[s]
        out.append(SweepBatch.from_recording(aligned.t, aligned.v[s], cur, sp))
    return out


def compute_observation(feature_set, protocol, X, Y, C, spike_times=None, *, feature_kwargs=None,
                        amplitude_tol=2.0, duration_tol=0.005, detect_kwargs=None, return_aligned=False):
    """Feature vector ``(F,)`` of a recording, computed exactly like the simulations.

    Spikes are detected on the raw (native-rate) sweeps when ``spike_times``
    is None (IPFX, imported lazily). The recording is then aligned to the
    protocol (:func:`~.stimulus.align_recording_to_protocol`) and run through
    ``feature_set``.
    """
    from .stimulus import align_recording_to_protocol

    fs = get_feature_set(feature_set) if not isinstance(feature_set, FeatureSet) else feature_set
    if spike_times is None:
        from ..utils.snm_utils import detect_spike_times
        from .stimulus import _as_sweeps
        # one sweep at a time, so uneven sweep lengths (lists from the NWB loader) work too
        spike_times = [detect_spike_times(x.reshape(1, -1), y.reshape(1, -1), c.reshape(1, -1),
                                          **(detect_kwargs or {}))[0]
                       for x, y, c in zip(_as_sweeps(X), _as_sweeps(Y), _as_sweeps(C))]
    aligned = align_recording_to_protocol(X, Y, C, protocol, spike_times=spike_times, amplitude_tol=amplitude_tol,
                                          duration_tol=duration_tol)
    x = fs.compute(batches_from_aligned(aligned, protocol), protocol, **(feature_kwargs or {}))[0]
    return (x, aligned) if return_aligned else x
