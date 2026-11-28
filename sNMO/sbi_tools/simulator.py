"""Batched Brian2 simulation -> feature vectors, with resumable chunked runs.

:class:`BrianFeatureSimulator` maps physical parameter rows to feature rows by
simulating every protocol sweep for all rows at once (one neuron per row).
:func:`run_simulations` drives it chunk by chunk, writing each chunk
atomically so an interrupted run resumes where it stopped.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path

import numpy as np

from .config import model_label, model_to_json, model_from_json
from .features import SweepBatch, get_feature_set
from .params import ParamSpace
from .stimulus import StimulusProtocol

__all__ = ["BrianFeatureSimulator", "run_simulations", "load_sims", "MANIFEST_NAME"]

logger = logging.getLogger(__name__)
MANIFEST_NAME = "manifest.json"
_CHUNK_FMT = "chunk_{:05d}.npz"


def _hash_json(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


class BrianFeatureSimulator:
    """Simulate a model on a protocol and return feature vectors.

    Parameters
    ----------
    model : str or dict
        Built-in name, ``"pkg.mod:ATTR"``, or a model dict (stored as JSON so
        the simulator pickles cleanly into worker processes).
    param_space : ParamSpace
    protocol : StimulusProtocol
    features : str
        Registered feature-set name.
    feature_kwargs : dict, optional
    feature_module : str, optional
        Module to import before looking up ``features`` (plugins).
    codegen_target : {"auto", "numpy", "cython"} or None
        Set ``brian2.prefs.codegen.target`` before simulating; None leaves it alone.
    sim_dt, record_dt : float, optional
        Integration / recording timesteps in ms. ``record_dt`` defaults to the
        protocol dt. ``sim_dt`` defaults to Brian2's defaultclock, or the
        protocol dt if that is finer.
    max_abs_feature : float
        Rows with any non-finite feature or ``|x| > max_abs_feature`` become NaN.
    """

    def __init__(self, model, param_space, protocol, features="standard", feature_kwargs=None, *,
                 feature_module=None, codegen_target="auto", sim_dt=None, record_dt=None, max_abs_feature=1e4):
        if not isinstance(param_space, ParamSpace):
            raise TypeError("param_space must be a ParamSpace")
        if not isinstance(protocol, StimulusProtocol):
            raise TypeError("protocol must be a StimulusProtocol")
        self.model_json = model_to_json(model)
        self.param_space = param_space
        self.protocol = protocol
        self.features = features
        self.feature_kwargs = dict(feature_kwargs or {})
        self.feature_module = feature_module
        self.codegen_target = codegen_target
        self.sim_dt = sim_dt
        self.record_dt = record_dt
        self.max_abs_feature = float(max_abs_feature) if max_abs_feature is not None else np.inf
        self._model = None
        self._fs = None
        self.feature_names = self.feature_set.feature_names(protocol, **self.feature_kwargs)

    # --- pickling: drop the live Brian2 objects -------------------------
    def __getstate__(self):
        d = self.__dict__.copy()
        d["_model"] = None
        d["_fs"] = None
        return d

    @property
    def feature_set(self):
        if self._fs is None:
            self._fs = get_feature_set(self.features, module=self.feature_module)
        return self._fs

    @property
    def n_features(self):
        return len(self.feature_names) if self.feature_names is not None else None

    @property
    def model_name(self):
        return model_label(self.model_json)

    def spec(self):
        """JSON-safe description used for hashing and bundle metadata."""
        return {"model": self.model_json, "features": {"name": self.features, "module": self.feature_module,
                                                      "kwargs": self.feature_kwargs, "names": self.feature_names},
                "sim_dt": self.sim_dt, "record_dt": self.record_dt, "max_abs_feature": self.max_abs_feature}

    def _effective_sim_dt(self):
        if self.sim_dt:
            return float(self.sim_dt)
        from brian2 import defaultclock, ms
        default = float(defaultclock.dt / ms)
        return self.protocol.dt if self.protocol.dt < default - 1e-12 else None

    def _get_model(self):
        if self._model is None:
            from ..b2_model.brian2_model import brian2_model
            m = brian2_model(model=model_from_json(self.model_json))
            self.protocol.attach_to_model(m)
            m.sim_dt = self._effective_sim_dt()
            m.record_dt = self.record_dt
            self._model = m
        return self._model

    def simulate(self, theta_phys):
        """Feature rows ``(n, F)`` float32 for physical parameter rows ``(n, d)``."""
        theta_phys = np.atleast_2d(np.asarray(theta_phys, dtype=float))
        if theta_phys.shape[1] != self.param_space.dim:
            raise ValueError(f"Expected {self.param_space.dim} parameters ({self.param_space.names}), "
                             f"got shape {theta_phys.shape}")
        n = theta_phys.shape[0]
        if n == 0:
            return np.zeros((0, self.n_features or 0), dtype=np.float32)
        if self.codegen_target:
            import brian2
            brian2.prefs.codegen.target = self.codegen_target
        m = self._get_model()
        m.set_params(self.param_space.fixed_quantities())
        m.set_params(self.param_space.to_quantities(theta_phys))
        m.N = n
        batches = []
        for s in range(self.protocol.n_sweeps):
            M, V = m.run_sim(sweepNumber=s)
            batches.append(SweepBatch.from_monitors(M, V, self.protocol.currents[s], output_var=m._output_var,
                                                    output_unit=m._output_unit))
            del M, V
        with np.errstate(all="ignore"):
            x = self.feature_set.compute(batches, self.protocol, **self.feature_kwargs)
        del batches
        bad = ~np.all(np.isfinite(x), axis=1) | np.any(np.abs(x) > self.max_abs_feature, axis=1)
        x = x.astype(np.float32)
        x[bad] = np.nan
        return x

    def __call__(self, theta):
        """sbi-style call: theta-space tensor in, float32 tensor out."""
        import torch
        phys = self.param_space.to_physical(theta)
        return torch.as_tensor(self.simulate(phys), dtype=torch.float32)

    def hashes(self):
        return {"params": _hash_json(self.param_space.to_dict()), "protocol": self.protocol.fingerprint(),
                "model": _hash_json(self.model_json),
                "features": _hash_json({"name": self.features, "module": self.feature_module,
                                        "kwargs": self.feature_kwargs, "names": self.feature_names,
                                        "max_abs_feature": self.max_abs_feature, "sim_dt": self.sim_dt,
                                        "record_dt": self.record_dt})}


# ----------------------------------------------------------------------
# Chunked runs
# ----------------------------------------------------------------------

def _atomic_save_npy(path, arr):
    tmp = f"{path}.tmp.{os.getpid()}.npy"
    np.save(tmp, arr)
    os.replace(tmp, path)


def _atomic_write_json(path, obj):
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=True, default=str)
    os.replace(tmp, path)


def _run_chunk(sim, theta, path, start, stop):
    t0 = time.time()
    x = sim.simulate(theta)
    tmp = f"{path}.tmp.{os.getpid()}.npz"
    np.savez(tmp, x=x, start=np.int64(start), stop=np.int64(stop))
    os.replace(tmp, path)
    return start, stop, time.time() - t0, float(np.mean(~np.isfinite(x).all(axis=1))) if len(x) else 0.0


def _chunk_ok(path, start, stop, n_features):
    try:
        with np.load(path) as z:
            return (int(z["start"]) == start and int(z["stop"]) == stop and z["x"].shape[0] == stop - start
                    and (n_features is None or z["x"].shape[1] == n_features))
    except Exception:
        return False


def run_simulations(sim, n_sims, out_dir, *, chunk_size=2000, n_workers=1, seed=0, resume=True, progress=True):
    """Simulate ``n_sims`` prior draws into ``out_dir``; returns ``(theta_phys, x)``.

    Layout of ``out_dir``: ``manifest.json`` (hashes of params, protocol, model
    and features, plus seed and chunk size), ``theta.npy`` (physical, drawn
    once from the prior with ``seed``), ``chunk_XXXXX.npz`` and, at the end,
    ``x.npy``. With ``resume=True`` existing chunks are reused; a manifest
    mismatch refuses to resume. ``resume=False`` discards previous chunks.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n_sims, chunk_size = int(n_sims), int(chunk_size)
    if n_sims <= 0 or chunk_size <= 0:
        raise ValueError("n_sims and chunk_size must be positive")
    manifest = {"format": "snmo-sims", "version": 1, "hashes": sim.hashes(), "seed": int(seed),
                "chunk_size": chunk_size, "n_sims": n_sims, "param_names": sim.param_space.names,
                "param_space": sim.param_space.to_dict(), "feature_names": sim.feature_names,
                "model": sim.model_name}
    mpath = out / MANIFEST_NAME
    theta_path = out / "theta.npy"
    if mpath.exists() and resume:
        with open(mpath) as f:
            old = json.load(f)
        diffs = [k for k in ("hashes", "seed", "chunk_size") if old.get(k) != manifest[k]]
        if diffs:
            detail = {k: (old.get(k), manifest[k]) for k in diffs}
            raise ValueError(f"Refusing to resume in {out}: the existing simulations were made with different "
                             f"settings {detail}. Use a new output directory or resume=False.")
    elif mpath.exists() and not resume:
        for p in out.glob("chunk_*.npz"):
            p.unlink()
        for p in (theta_path, out / "x.npy"):
            if p.exists():
                p.unlink()

    theta_phys = sim.param_space.sample_physical(n_sims, rng=seed)
    if theta_path.exists():
        old_theta = np.load(theta_path)
        k = min(len(old_theta), n_sims)
        if not np.array_equal(old_theta[:k], theta_phys[:k]):
            raise ValueError(f"{theta_path} does not match the seeded prior draws; refusing to resume")
    if not theta_path.exists() or len(np.load(theta_path, mmap_mode="r")) != n_sims:
        _atomic_save_npy(theta_path, theta_phys)
    _atomic_write_json(mpath, manifest)

    chunks = [(k, s, min(s + chunk_size, n_sims)) for k, s in enumerate(range(0, n_sims, chunk_size))]
    nf = sim.n_features
    todo = [(k, s, e) for k, s, e in chunks if not _chunk_ok(out / _CHUNK_FMT.format(k), s, e, nf)]
    if progress:
        print(f"[sims] {len(chunks) - len(todo)}/{len(chunks)} chunks cached in {out}; {len(todo)} to run "
              f"({n_workers} worker{'s' if n_workers != 1 else ''})", flush=True)
    t_all = time.time()
    if todo:
        if n_workers and n_workers > 1:
            from joblib import Parallel, delayed
            results = Parallel(n_jobs=n_workers, backend="loky", return_as="generator_unordered")(
                delayed(_run_chunk)(sim, theta_phys[s:e], str(out / _CHUNK_FMT.format(k)), s, e) for k, s, e in todo)
            for i, (s, e, dt_s, bad) in enumerate(results, 1):
                if progress:
                    print(f"[sims] chunk {i}/{len(todo)} rows {s}-{e}: {dt_s:.1f} s, invalid {bad:.1%}", flush=True)
        else:
            for i, (k, s, e) in enumerate(todo, 1):
                _, _, dt_s, bad = _run_chunk(sim, theta_phys[s:e], str(out / _CHUNK_FMT.format(k)), s, e)
                if progress:
                    print(f"[sims] chunk {i}/{len(todo)} rows {s}-{e}: {dt_s:.1f} s, invalid {bad:.1%}", flush=True)
    x = np.full((n_sims, nf), np.nan, dtype=np.float32) if nf else None
    for k, s, e in chunks:
        with np.load(out / _CHUNK_FMT.format(k)) as z:
            if x is None:
                x = np.full((n_sims, z["x"].shape[1]), np.nan, dtype=np.float32)
            x[s:e] = z["x"]
    _atomic_save_npy(out / "x.npy", x)
    if progress and todo:
        print(f"[sims] done in {time.time() - t_all:.1f} s; invalid {np.mean(~np.isfinite(x).all(axis=1)):.1%}",
              flush=True)
    return theta_phys, x


def load_sims(spec):
    """Load ``(theta_phys, x, info)`` from simulations on disk.

    ``spec`` may be a ``sims/`` directory (chunks or ``theta.npy`` + ``x.npy``),
    a ``(theta.npy, x.npy)`` pair (also as ``"a.npy,b.npy"``), or a legacy tag
    prefix such as ``.../ADIF_posterior`` (reads ``_theta_ds.npy`` / ``_res_ds.npy``).
    """
    info = {}
    if isinstance(spec, str) and "," in spec:
        spec = tuple(s.strip() for s in spec.split(","))
    if isinstance(spec, (tuple, list)):
        if len(spec) != 2:
            raise ValueError("Give (theta.npy, x.npy)")
        theta, x = np.load(spec[0]), np.load(spec[1])
        info["source"] = [str(p) for p in spec]
    else:
        p = Path(spec)
        if p.is_dir():
            mpath = p / MANIFEST_NAME
            if mpath.exists():
                with open(mpath) as f:
                    info["manifest"] = json.load(f)
            theta = np.load(p / "theta.npy")
            if (p / "x.npy").exists():
                x = np.load(p / "x.npy")
            else:
                chunks = sorted(p.glob("chunk_*.npz"))
                if not chunks:
                    raise FileNotFoundError(f"{p} has no x.npy or chunk files")
                x = None
                for c in chunks:
                    with np.load(c) as z:
                        if x is None:
                            x = np.full((len(theta), z["x"].shape[1]), np.nan, dtype=np.float32)
                        x[int(z["start"]):int(z["stop"])] = z["x"]
            info["source"] = str(p)
        else:
            tp, xp = Path(f"{p}_theta_ds.npy"), Path(f"{p}_res_ds.npy")
            if not (tp.exists() and xp.exists()):
                raise FileNotFoundError(f"{spec}: not a sims directory, and no {tp.name}/{xp.name} pair found")
            theta, x = np.load(tp), np.load(xp)
            info["source"] = [str(tp), str(xp)]
            info["legacy"] = True
    theta = np.asarray(theta, dtype=float)
    x = np.asarray(x, dtype=np.float32)
    if theta.shape[0] != x.shape[0]:
        raise ValueError(f"theta has {theta.shape[0]} rows but x has {x.shape[0]}")
    return theta, x, info
