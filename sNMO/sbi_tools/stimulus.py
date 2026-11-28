"""Stimulus protocols for amortized posteriors.

The protocol, not the data, defines the sweeps and their order. This keeps the
feature layout fixed across cells, which an amortized posterior needs. A
recording is mapped onto a protocol with :func:`align_recording_to_protocol`:
it selects sweeps by step amplitude, shifts them so the step onsets coincide,
and resamples them onto the protocol's time grid.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np

__all__ = ["StimulusProtocol", "AlignedRecording", "step_protocol", "protocol_from_file",
           "load_recording", "detect_step", "align_recording_to_protocol", "protocol_from_config",
           "resolve_subthreshold"]

_EPS_T = 1e-9  # seconds; tolerance for float time comparisons


@dataclass
class StimulusProtocol:
    """A set of current-injection sweeps on a shared, uniform time grid.

    Attributes
    ----------
    currents : ndarray, shape (S, T)
        Injected current per sweep, in the model's input units (pA for built-ins).
    dt : float
        Sample interval in ms.
    onset, offset : float
        Step onset / offset in seconds (shared by all sweeps).
    amplitudes : ndarray, shape (S,)
        Step amplitude per sweep (relative to ``holding``).
    holding : float
        Baseline current.
    subthreshold : list of int
        Indices of the sweeps used for subthreshold features.
    source : dict
        How the protocol was made (JSON-safe; stored in bundle metadata).
    """

    currents: np.ndarray
    dt: float
    onset: float
    offset: float
    amplitudes: np.ndarray
    holding: float = 0.0
    subthreshold: list = field(default_factory=list)
    source: dict = field(default_factory=dict)

    def __post_init__(self):
        self.currents = np.atleast_2d(np.asarray(self.currents, dtype=float))
        self.amplitudes = np.asarray(self.amplitudes, dtype=float).reshape(-1)
        self.dt = float(self.dt)
        self.onset = float(self.onset)
        self.offset = float(self.offset)
        self.holding = float(self.holding)
        self.subthreshold = [int(i) for i in self.subthreshold]
        if self.currents.shape[0] != self.amplitudes.shape[0]:
            raise ValueError(f"{self.currents.shape[0]} current sweeps but {self.amplitudes.shape[0]} amplitudes")
        if not 0 <= self.onset < self.offset <= self.duration + _EPS_T:
            raise ValueError(f"Need 0 <= onset < offset <= duration; got onset={self.onset}, "
                             f"offset={self.offset}, duration={self.duration}")
        bad = [i for i in self.subthreshold if not 0 <= i < self.n_sweeps]
        if bad:
            raise ValueError(f"subthreshold sweep indices out of range: {bad}")

    # --- shape / time ---------------------------------------------------
    @property
    def n_sweeps(self):
        return self.currents.shape[0]

    @property
    def n_samples(self):
        return self.currents.shape[1]

    @property
    def duration(self):
        """Sweep length in seconds."""
        return self.n_samples * self.dt / 1000.0

    @property
    def t(self):
        """Time grid in seconds, shape (T,)."""
        return np.arange(self.n_samples) * (self.dt / 1000.0)

    @property
    def suprathreshold(self):
        sub = set(self.subthreshold)
        return [i for i in range(self.n_sweeps) if i not in sub]

    @property
    def step_duration(self):
        return self.offset - self.onset

    # --- model hookup ---------------------------------------------------
    def attach_to_model(self, model):
        """Attach the protocol to a ``brian2_model`` (``add_real_data`` + dt + run time)."""
        S, T = self.currents.shape
        X = np.tile(self.t, (S, 1))
        model.add_real_data(X, np.zeros((S, T)), self.currents.copy(), [np.array([]) for _ in range(S)],
                            list(self.subthreshold), self.suprathreshold)
        model.dt = self.dt
        model._run_time = self.duration
        return model

    # --- serialization ----------------------------------------------------
    def to_dict(self, include_currents=False):
        d = {"dt": self.dt, "onset": self.onset, "offset": self.offset, "n_samples": int(self.n_samples),
             "amplitudes": self.amplitudes.tolist(), "holding": self.holding,
             "subthreshold": list(self.subthreshold), "source": _json_safe(self.source)}
        if include_currents:
            d["currents"] = self.currents.tolist()
        return d

    @classmethod
    def from_dict(cls, d, currents=None):
        """Rebuild from :meth:`to_dict`. ``currents`` (S, T) overrides the stored/regenerated ones."""
        if currents is None:
            currents = d.get("currents")
        if currents is None:
            src = d.get("source") or {}
            if src.get("type") != "steps":
                raise ValueError("Protocol dict has no currents and is not a synthetic step protocol")
            currents = _step_currents(d["amplitudes"], d["onset"], d["offset"], d["n_samples"], d["dt"], d["holding"])
        return cls(currents=np.asarray(currents, dtype=float), dt=d["dt"], onset=d["onset"], offset=d["offset"],
                   amplitudes=d["amplitudes"], holding=d.get("holding", 0.0),
                   subthreshold=d.get("subthreshold", []), source=d.get("source") or {})

    def fingerprint(self):
        """Stable content hash (layout + currents) used by the simulation manifest."""
        import hashlib
        h = hashlib.sha256()
        h.update(json.dumps(self.to_dict(), sort_keys=True).encode())
        h.update(np.ascontiguousarray(self.currents, dtype=np.float64).tobytes())
        return h.hexdigest()[:16]


def _json_safe(obj):
    return json.loads(json.dumps(obj, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


def resolve_subthreshold(amplitudes, subthreshold):
    """Turn a ``subthreshold`` spec into sweep indices.

    ``"negative"`` (amplitude < 0), ``"nonpositive"``, ``"all"``, ``"none"``/None,
    or an explicit list of *amplitudes*.
    """
    amps = np.asarray(amplitudes, dtype=float)
    if subthreshold is None or (isinstance(subthreshold, str) and subthreshold == "none"):
        return []
    if isinstance(subthreshold, str):
        if subthreshold == "negative":
            return [int(i) for i in np.nonzero(amps < 0)[0]]
        if subthreshold == "nonpositive":
            return [int(i) for i in np.nonzero(amps <= 0)[0]]
        if subthreshold == "all":
            return list(range(len(amps)))
        raise ValueError(f"Unknown subthreshold spec {subthreshold!r}")
    out = []
    for a in subthreshold:
        hits = np.nonzero(np.isclose(amps, float(a)))[0]
        if len(hits) == 0:
            raise ValueError(f"subthreshold amplitude {a} is not in the protocol amplitudes {amps.tolist()}")
        out.extend(int(h) for h in hits)
    return sorted(set(out))


def _step_currents(amplitudes, onset, offset, n_samples, dt, holding):
    t = np.arange(int(n_samples)) * (float(dt) / 1000.0)
    on = (t >= onset - _EPS_T) & (t < offset - _EPS_T)
    amps = np.asarray(amplitudes, dtype=float).reshape(-1, 1)
    return float(holding) + amps * on[None, :]


def step_protocol(amplitudes=(-70, -50, 50, 70), onset=0.3, offset=1.3, duration=1.5, dt=0.1, holding=0.0,
                  subthreshold="negative"):
    """Synthetic square-step protocol.

    Parameters
    ----------
    amplitudes : sequence of float
        Step amplitudes (input units, pA for built-in models), in sweep order.
    onset, offset, duration : float
        Seconds.
    dt : float
        Sample interval in ms.
    holding : float
        Baseline current added to every sample.
    subthreshold : str or list
        See :func:`resolve_subthreshold`.
    """
    n = int(round(duration * 1000.0 / dt))
    currents = _step_currents(amplitudes, onset, offset, n, dt, holding)
    amps = np.asarray(amplitudes, dtype=float)
    return StimulusProtocol(currents=currents, dt=dt, onset=onset, offset=offset, amplitudes=amps, holding=holding,
                            subthreshold=resolve_subthreshold(amps, subthreshold),
                            source={"type": "steps", "subthreshold_spec": subthreshold})


# ----------------------------------------------------------------------
# Recordings
# ----------------------------------------------------------------------

def _default_stim_names():
    path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "optimizer_settings.json")
    try:
        with open(path) as f:
            s = json.load(f)
        return s.get("stim_names_inc"), s.get("stim_names_exc")
    except (OSError, ValueError):  # pragma: no cover
        return None, None


def load_recording(path, stim_names_inc=None, stim_names_exc=None):
    """Load an NWB/ABF file as ``(X, Y, C)`` (s, mV, pA), each ``(n_sweeps, n_samples)``.

    For NWB files, sweeps are filtered by stimulus-description substrings
    (``stim_names_inc`` / ``stim_names_exc``, default: the ones in
    ``optimizer_settings.json``). The loader's global filter is restored
    afterwards. Uneven sweeps come back as lists of 1-D arrays.
    """
    from ..utils import loadNWB as lnwb

    inc_default, exc_default = _default_stim_names()
    inc = list(stim_names_inc) if stim_names_inc is not None else inc_default
    exc = list(stim_names_exc) if stim_names_exc is not None else exc_default
    g = lnwb.global_stim_names
    old = (g.stim_inc, g.stim_exc)
    try:
        if inc is not None:
            g.stim_inc = inc
        if exc is not None:
            g.stim_exc = exc
        out = lnwb.loadFile(str(path))
    finally:
        g.stim_inc, g.stim_exc = old
    X, Y, C = out[:3]
    if isinstance(X, np.ndarray) and X.dtype != object:
        return np.asarray(X, float), np.asarray(Y, float), np.asarray(C, float)
    return ([np.asarray(x, float) for x in X], [np.asarray(y, float) for y in Y], [np.asarray(c, float) for c in C])


def detect_step(c, tol=None, baseline=None):
    """Find the main current step in one sweep.

    The step is the *longest* contiguous run away from baseline, so short
    test pulses are ignored. Baseline defaults to the median of the first
    0.5 % of samples.

    Returns
    -------
    dict
        ``start`` / ``stop`` (sample indices, stop exclusive; None if no step),
        ``amplitude`` (step minus baseline; 0.0 if none), ``baseline``.
    """
    c = np.asarray(c, dtype=float).reshape(-1)
    if baseline is None:
        k = max(1, len(c) // 200)
        baseline = float(np.median(c[:k]))
    dev = np.abs(c - baseline)
    if tol is None:
        tol = max(1e-6, 1e-3 * float(np.max(dev)) if len(dev) else 0.0)
    away = dev > tol
    if not away.any():
        return {"start": None, "stop": None, "amplitude": 0.0, "baseline": baseline}
    padded = np.concatenate(([False], away, [False]))
    edges = np.flatnonzero(np.diff(padded.astype(np.int8)))
    starts, stops = edges[0::2], edges[1::2]
    j = int(np.argmax(stops - starts))
    start, stop = int(starts[j]), int(stops[j])
    amp = float(np.median(c[start:stop]) - baseline)
    return {"start": start, "stop": stop, "amplitude": amp, "baseline": baseline}


@dataclass
class AlignedRecording:
    """A recording resampled onto a protocol's grid (sweeps in protocol order)."""

    t: np.ndarray            # (T,) seconds, == protocol.t
    v: np.ndarray            # (S, T)
    i: np.ndarray            # (S, T) recorded current, resampled
    spike_times: list        # S arrays, seconds, protocol time base
    sweep_index: list        # source sweep index for each protocol sweep
    shift: list              # seconds subtracted from source times
    amplitudes: list         # measured amplitudes of the chosen sweeps


def _as_sweeps(A):
    if isinstance(A, np.ndarray) and A.dtype != object:
        A = np.atleast_2d(A)
        return [A[k] for k in range(A.shape[0])]
    return [np.asarray(a, dtype=float).reshape(-1) for a in A]


def align_recording_to_protocol(X, Y, C, protocol, spike_times=None, amplitude_tol=2.0, duration_tol=0.005):
    """Select, shift, crop and resample recorded sweeps to match ``protocol``.

    Parameters
    ----------
    X, Y, C : arrays ``(n_sweeps, n_samples)`` or lists of 1-D arrays
        Time (s), voltage, current of the recording.
    protocol : StimulusProtocol
    spike_times : list of arrays, optional
        Spike times (s) per *source* sweep; shifted into protocol time.
    amplitude_tol : float
        Max |measured - protocol| amplitude difference to accept a sweep.
    duration_tol : float
        Max |measured - protocol| step-duration difference (s).

    Raises
    ------
    ValueError
        If a protocol amplitude has no matching sweep (the message lists the
        available amplitudes), if the step duration differs, or if the
        recording is too short around the step.
    """
    Xs, Ys, Cs = _as_sweeps(X), _as_sweeps(Y), _as_sweeps(C)
    if not (len(Xs) == len(Ys) == len(Cs)):
        raise ValueError("X, Y and C have different numbers of sweeps")
    if spike_times is not None and len(spike_times) != len(Xs):
        raise ValueError(f"spike_times has {len(spike_times)} sweeps, recording has {len(Xs)}")
    for k, (x, y, c) in enumerate(zip(Xs, Ys, Cs)):
        if not (len(x) == len(y) == len(c)):
            raise ValueError(f"Sweep {k}: X, Y and C have different lengths ({len(x)}, {len(y)}, {len(c)})")
    steps = [detect_step(c) for c in Cs]
    measured = np.array([s["amplitude"] for s in steps])

    used = set()
    out_v, out_i, out_sp, idx, shifts, amps = [], [], [], [], [], []
    t_proto = protocol.t
    for amp_target in protocol.amplitudes:
        cand = [k for k in range(len(steps)) if k not in used and abs(measured[k] - amp_target) <= amplitude_tol]
        if not cand:
            avail = sorted({round(float(a), 2) for a in measured})
            raise ValueError(f"No sweep with amplitude {amp_target:g} (+/- {amplitude_tol:g}); "
                             f"available amplitudes: {avail}")
        k = min(cand, key=lambda j: abs(measured[j] - amp_target))
        used.add(k)
        st, x = steps[k], Xs[k]
        if amp_target == 0 or st["start"] is None:
            ref = [s for s in steps if s["start"] is not None]
            if not ref:
                raise ValueError("Cannot locate the step onset: no sweep has a current step")
            start_idx = int(np.median([s["start"] for s in ref]))
            dur = protocol.step_duration
        else:
            start_idx = st["start"]
            stop_t = x[st["stop"]] if st["stop"] < len(x) else x[-1] + (x[-1] - x[-2])
            dur = float(stop_t - x[start_idx])
            if abs(dur - protocol.step_duration) > duration_tol:
                raise ValueError(f"Sweep {k} (amplitude {measured[k]:g}) has a {dur * 1000:.1f} ms step, protocol "
                                 f"expects {protocol.step_duration * 1000:.1f} ms (tolerance {duration_tol * 1000:g} ms)")
        shift = float(x[start_idx] - protocol.onset)
        t_src = t_proto + shift
        rec_dt = float(np.median(np.diff(x))) if len(x) > 1 else protocol.dt / 1000.0
        if t_src[0] < x[0] - 0.5 * rec_dt or t_src[-1] > x[-1] + 0.5 * rec_dt:
            raise ValueError(f"Sweep {k}: recording spans [{x[0]:.3f}, {x[-1]:.3f}] s but the protocol needs "
                             f"[{t_src[0]:.3f}, {t_src[-1]:.3f}] s ({protocol.onset:g} s before the step onset "
                             f"and {protocol.duration - protocol.onset:g} s after)")
        out_v.append(np.interp(t_src, x, Ys[k]))
        out_i.append(np.interp(t_src, x, Cs[k]))
        if spike_times is not None:
            sp = np.asarray(spike_times[k], dtype=float).reshape(-1) - shift
            sp = sp[(sp >= -_EPS_T) & (sp < protocol.duration)]
        else:
            sp = None
        out_sp.append(sp)
        idx.append(k)
        shifts.append(shift)
        amps.append(float(measured[k]))
    return AlignedRecording(t=t_proto, v=np.vstack(out_v), i=np.vstack(out_i),
                            spike_times=out_sp if spike_times is not None else None,
                            sweep_index=idx, shift=shifts, amplitudes=amps)


def protocol_from_file(path, amplitudes, *, dt=0.1, pre=0.3, post=0.2, amplitude_tol=2.0, subthreshold="negative",
                       stim_names_inc=None, stim_names_exc=None, duration_tol=0.005):
    """Copy a protocol from a reference recording.

    For each amplitude, the matching sweep's current is cut to
    ``[onset - pre, offset + post]`` and decimated to ``dt`` with
    ``np.interp``. All selected sweeps must share one step duration.
    """
    X, Y, C = load_recording(path, stim_names_inc, stim_names_exc)
    Xs, Cs = _as_sweeps(X), _as_sweeps(C)
    steps = [detect_step(c) for c in Cs]
    measured = np.array([s["amplitude"] for s in steps])
    chosen = []
    for a in amplitudes:
        cand = [k for k in range(len(steps)) if k not in chosen and steps[k]["start"] is not None
                and abs(measured[k] - a) <= amplitude_tol]
        if not cand:
            avail = sorted({round(float(m), 2) for m in measured})
            raise ValueError(f"{path}: no sweep with amplitude {a:g} (+/- {amplitude_tol:g}); available: {avail}")
        chosen.append(min(cand, key=lambda j: abs(measured[j] - a)))
    durs = []
    for k in chosen:
        x, st = Xs[k], steps[k]
        stop_t = x[st["stop"]] if st["stop"] < len(x) else x[-1]
        durs.append(float(stop_t - x[st["start"]]))
    step_dur = float(np.median(durs))
    if max(abs(d - step_dur) for d in durs) > duration_tol:
        raise ValueError(f"{path}: selected sweeps have different step durations (s): {durs}")
    n = int(round((pre + step_dur + post) * 1000.0 / dt))
    t = np.arange(n) * (dt / 1000.0)
    rows = []
    for k in chosen:
        x, st = Xs[k], steps[k]
        t_src = t + (x[st["start"]] - pre)
        if t_src[0] < x[0] - 1e-6 or t_src[-1] > x[-1] + 1e-6:
            raise ValueError(f"{path}: sweep {k} is too short for pre={pre} s / post={post} s around its step")
        rows.append(np.interp(t_src, x, Cs[k]))
    currents = np.vstack(rows)
    baseline = float(np.median([steps[k]["baseline"] for k in chosen]))
    amps = np.array([measured[k] for k in chosen])
    return StimulusProtocol(currents=currents, dt=dt, onset=pre, offset=pre + step_dur, amplitudes=amps,
                            holding=baseline, subthreshold=resolve_subthreshold(amps, subthreshold)
                            if isinstance(subthreshold, str) or subthreshold is None
                            else _closest_indices(amps, subthreshold, amplitude_tol),
                            source={"type": "file", "path": os.path.abspath(str(path)),
                                    "requested_amplitudes": [float(a) for a in amplitudes],
                                    "source_sweeps": [int(k) for k in chosen], "pre": pre, "post": post})


def _closest_indices(amps, wanted, tol):
    out = []
    for a in wanted:
        d = np.abs(np.asarray(amps) - float(a))
        if d.min() > tol:
            raise ValueError(f"subthreshold amplitude {a} not in protocol amplitudes {list(amps)}")
        out.append(int(np.argmin(d)))
    return sorted(set(out))


def protocol_from_config(cfg):
    """Build a protocol from the ``stimulus`` section of the posterior config."""
    kind = cfg.get("type", "steps")
    if kind == "steps":
        return step_protocol(cfg["amplitudes"], onset=cfg["onset"], offset=cfg["offset"], duration=cfg["duration"],
                             dt=cfg["dt"], holding=cfg.get("holding", 0.0),
                             subthreshold=cfg.get("subthreshold_sweeps", "negative"))
    if kind == "file":
        if not cfg.get("path"):
            raise ValueError("stimulus.type='file' needs stimulus.path")
        return protocol_from_file(cfg["path"], cfg["amplitudes"], dt=cfg["dt"], pre=cfg.get("pre", 0.3),
                                  post=cfg.get("post", 0.2), amplitude_tol=cfg.get("amplitude_tol", 2.0),
                                  subthreshold=cfg.get("subthreshold_sweeps", "negative"),
                                  stim_names_inc=cfg.get("stim_names_inc"), stim_names_exc=cfg.get("stim_names_exc"))
    raise ValueError(f"Unknown stimulus.type {kind!r} (expected 'steps' or 'file')")
