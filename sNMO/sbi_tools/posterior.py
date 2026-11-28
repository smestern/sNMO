"""NPE training and the portable :class:`PosteriorBundle`.

Bundle format (``<tag>_bundle.pt``, written with ``torch.save`` and read with
``torch.load(weights_only=True)``) holds only primitives and tensors:

* ``meta``: JSON-safe dict (model, param space, protocol, feature spec and
  names, estimator kwargs, simulation stats, ``x_stats``, diagnostics,
  resolved config, package versions). Mirrored to ``<tag>_bundle.json``.
* ``protocol_currents``, ``estimator_state_dict``, and ``theta_sample`` /
  ``x_sample`` (<= 1000 rows, theta space) used only to instantiate the
  network before ``load_state_dict``.

Rebuilding the network from kwargs + state dict survives sbi upgrades, which
pickled posterior objects do not.
"""
from __future__ import annotations

import json
import logging
import os
import pickle
import warnings
from pathlib import Path

import numpy as np
import torch

from .features import compute_observation, get_feature_set
from .params import ParamSpace
from .stimulus import StimulusProtocol, load_recording

__all__ = ["train_npe", "PosteriorBundle", "save_bundle", "load_bundle", "load_legacy_pickles",
           "load_posterior_any", "export_legacy_pickles", "estimator_kwargs_from_config", "versions",
           "BUNDLE_FORMAT", "BUNDLE_VERSION"]

logger = logging.getLogger(__name__)
BUNDLE_FORMAT = "snmo-posterior-bundle"
BUNDLE_VERSION = 1
_ESTIMATOR_KEYS = ("model", "hidden_features", "num_transforms", "z_score_theta", "z_score_x")


def versions():
    import brian2
    import sbi

    from .. import __version__ as snmo_version
    return {"sNMO": snmo_version, "sbi": sbi.__version__, "torch": torch.__version__, "brian2": brian2.__version__,
            "numpy": np.__version__}


def estimator_kwargs_from_config(training):
    return {"model": training.get("density_estimator", "maf"),
            "hidden_features": int(training.get("hidden_features", 50)),
            "num_transforms": int(training.get("num_transforms", 5)),
            "z_score_theta": training.get("z_score_theta", "independent"),
            "z_score_x": training.get("z_score_x", "independent")}


def _finite_rows(*arrays):
    m = np.ones(len(arrays[0]), dtype=bool)
    for a in arrays:
        a = a.detach().cpu().numpy() if hasattr(a, "detach") else np.asarray(a)
        m &= np.all(np.isfinite(a.reshape(len(a), -1)), axis=1)
    return m


def train_npe(theta_t, x, prior, *, estimator_kwargs=None, training_batch_size=512, learning_rate=5e-4,
              validation_fraction=0.1, stop_after_epochs=20, max_num_epochs=1000, device="cpu", seed=None,
              show_progress=False):
    """Train a single-round NPE posterior on ``(theta_t, x)`` (theta space).

    Non-finite rows are dropped here. Returns ``(posterior, estimator, info)``.
    """
    from sbi.inference import NPE
    from sbi.neural_nets import posterior_nn

    theta_t = torch.as_tensor(np.asarray(theta_t, dtype=np.float32))
    x = torch.as_tensor(np.asarray(x, dtype=np.float32))
    keep = _finite_rows(theta_t, x)
    n_dropped = int((~keep).sum())
    theta_t, x = theta_t[torch.as_tensor(keep)], x[torch.as_tensor(keep)]
    if len(theta_t) < 10:
        raise ValueError(f"Only {len(theta_t)} valid simulations to train on ({n_dropped} invalid dropped)")
    kw = dict(estimator_kwargs or {"model": "maf"})
    if seed is not None:
        torch.manual_seed(int(seed))
    build = posterior_nn(**kw)
    inference = NPE(prior=prior, density_estimator=build, device=device, show_progress_bars=show_progress)
    inference.append_simulations(theta_t, x, exclude_invalid_x=False)
    estimator = inference.train(training_batch_size=int(training_batch_size), learning_rate=float(learning_rate),
                                validation_fraction=float(validation_fraction),
                                stop_after_epochs=int(stop_after_epochs), max_num_epochs=int(max_num_epochs),
                                show_train_summary=False)
    estimator.eval()
    posterior = inference.build_posterior(estimator)
    summ = getattr(inference, "_summary", {}) or {}
    info = {"n_train": int(len(theta_t)), "n_invalid_dropped": n_dropped,
            "epochs_trained": int((summ.get("epochs_trained") or [0])[-1]),
            "best_validation_loss": float((summ.get("best_validation_loss") or [np.nan])[-1]),
            "estimator_kwargs": kw}
    return posterior, estimator, info


def _x_stats(x):
    x = np.asarray(x, dtype=float)
    return {"min": np.nanmin(x, axis=0).tolist(), "max": np.nanmax(x, axis=0).tolist(),
            "mean": np.nanmean(x, axis=0).tolist(), "std": np.nanstd(x, axis=0).tolist(),
            "q01": np.nanquantile(x, 0.01, axis=0).tolist(), "q99": np.nanquantile(x, 0.99, axis=0).tolist()}


class PosteriorBundle:
    """An amortized posterior plus everything needed to use it on a new cell.

    Parameters are always exposed in *physical* units unless ``physical=False``.
    """

    def __init__(self, posterior, param_space, protocol=None, meta=None, estimator=None, theta_sample=None,
                 x_sample=None):
        self.posterior = posterior
        self.param_space = param_space
        self.protocol = protocol
        self.meta = dict(meta or {})
        self.estimator = estimator if estimator is not None else getattr(posterior, "posterior_estimator", None)
        self.theta_sample = theta_sample
        self.x_sample = x_sample
        self._fs = None

    # --- metadata shortcuts ---------------------------------------------
    @property
    def names(self):
        return self.param_space.names

    @property
    def feature_names(self):
        return (self.meta.get("features") or {}).get("names")

    @property
    def n_features(self):
        names = self.feature_names
        if names is not None:
            return len(names)
        if self.x_sample is not None:
            return int(self.x_sample.shape[1])
        return None

    @property
    def prior(self):
        p = getattr(self.posterior, "prior", None)
        return p if p is not None else self.param_space.prior()

    @property
    def feature_set(self):
        if self._fs is None:
            f = self.meta.get("features") or {}
            if not f.get("name"):
                raise RuntimeError("This posterior has no feature metadata (legacy pickle?)")
            self._fs = get_feature_set(f["name"], module=f.get("module"))
        return self._fs

    @property
    def feature_kwargs(self):
        return dict((self.meta.get("features") or {}).get("kwargs") or {})

    def __repr__(self):
        return (f"PosteriorBundle(tag={self.meta.get('tag')!r}, model={self.meta.get('model_label')!r}, "
                f"params={self.names}, n_features={self.n_features})")

    # --- x handling --------------------------------------------------------
    def check_x(self, x, z_thresh=6.0, warn=True):
        """Validate an observation: raises on wrong length / non-finite, warns when out of distribution.

        Returns the list of out-of-distribution feature names.
        """
        x = np.asarray(x.detach().cpu().numpy() if hasattr(x, "detach") else x, dtype=float).reshape(-1)
        nf = self.n_features
        if nf is not None and x.shape[0] != nf:
            raise ValueError(f"Observation has {x.shape[0]} features but the posterior expects {nf}"
                             + (f" ({self.feature_names})" if self.feature_names else ""))
        if not np.all(np.isfinite(x)):
            bad = np.flatnonzero(~np.isfinite(x)).tolist()
            raise ValueError(f"Observation has non-finite features at {bad}")
        st = self.meta.get("x_stats")
        ood = []
        if st:
            lo, hi = np.asarray(st["min"]), np.asarray(st["max"])
            mu, sd = np.asarray(st["mean"]), np.asarray(st["std"])
            with np.errstate(divide="ignore", invalid="ignore"):
                z = np.where(sd > 0, (x - mu) / sd, np.where(x == mu, 0.0, np.inf))
            names = self.feature_names or [f"x{i}" for i in range(len(x))]
            for i in np.flatnonzero((x < lo) | (x > hi) | (np.abs(z) > z_thresh)):
                ood.append(names[i])
            if ood and warn:
                detail = ", ".join(f"{names[i]}={x[i]:.4g} (train range [{lo[i]:.4g}, {hi[i]:.4g}])"
                                   for i in range(len(x)) if names[i] in ood)
                warnings.warn(f"Observation is outside the training distribution for {len(ood)} feature(s): {detail}",
                              stacklevel=2)
        return ood

    def _x_tensor(self, x):
        if x is None:
            x = getattr(self.posterior, "default_x", None)
            if x is None:
                raise ValueError("No observation given and no default x set")
            return x
        return torch.as_tensor(np.asarray(x.detach().cpu() if hasattr(x, "detach") else x, dtype=np.float32)
                               ).reshape(1, -1)

    def set_default_x(self, x):
        self.posterior.set_default_x(self._x_tensor(x))
        return self

    # --- inference ----------------------------------------------------------
    def sample(self, x=None, n=1000, physical=True, show_progress_bars=False, **kwargs):
        s = self.posterior.sample((int(n),), x=self._x_tensor(x), show_progress_bars=show_progress_bars, **kwargs)
        return self.param_space.to_physical(s) if physical else s

    def map(self, x=None, physical=True, **kwargs):
        """MAP estimate (sbi >= 0.27 takes x only through ``set_default_x``)."""
        kwargs.setdefault("show_progress_bars", False)
        old = getattr(self.posterior, "default_x", None)
        self.posterior.set_default_x(self._x_tensor(x))
        try:
            m = self.posterior.map(**kwargs).reshape(-1)
        finally:
            if old is not None:
                self.posterior.set_default_x(old)
        return self.param_space.to_physical(m) if physical else m

    def log_prob(self, theta_phys, x=None, norm_posterior=False, **kwargs):
        """Log density in *theta* coordinates (log10 axes for log parameters) of physical rows."""
        th = torch.as_tensor(self.param_space.to_theta(np.atleast_2d(theta_phys)), dtype=torch.float32)
        with torch.no_grad():
            lp = self.posterior.log_prob(th, x=self._x_tensor(x), norm_posterior=norm_posterior, **kwargs)
        return lp.cpu().numpy()

    # --- observations ---------------------------------------------------------
    def observe(self, X, Y, C, spike_times=None, check=True, **kwargs):
        """Real-cell observation built with this bundle's own protocol and features."""
        if self.protocol is None:
            raise RuntimeError("This posterior has no protocol (legacy pickle?); cannot build observations")
        x = compute_observation(self.feature_set, self.protocol, X, Y, C, spike_times=spike_times,
                                feature_kwargs=self.feature_kwargs, **kwargs)
        if check:
            self.check_x(x)
        return x

    def observe_file(self, path, stim_names_inc=None, stim_names_exc=None, **kwargs):
        src = (self.meta.get("config") or {}).get("stimulus") or {}
        inc = stim_names_inc if stim_names_inc is not None else src.get("stim_names_inc")
        exc = stim_names_exc if stim_names_exc is not None else src.get("stim_names_exc")
        X, Y, C = load_recording(path, inc, exc)
        kwargs.setdefault("amplitude_tol", src.get("amplitude_tol", 2.0))
        return self.observe(X, Y, C, **kwargs)

    def simulator(self, **overrides):
        """Rebuild the training simulator from metadata alone."""
        from .simulator import BrianFeatureSimulator
        sm = self.meta.get("simulator") or {}
        f = self.meta.get("features") or {}
        kw = dict(features=f.get("name", "standard"), feature_kwargs=f.get("kwargs") or {},
                  feature_module=f.get("module"), codegen_target=sm.get("codegen_target", "auto"),
                  sim_dt=sm.get("sim_dt"), record_dt=sm.get("record_dt"),
                  max_abs_feature=sm.get("max_abs_feature", 1e4))
        kw.update(overrides)
        if self.protocol is None or "model" not in self.meta:
            raise RuntimeError("This posterior has no model/protocol metadata")
        return BrianFeatureSimulator(self.meta["model"], self.param_space, self.protocol, **kw)

    def save(self, path, **kwargs):
        return save_bundle(self, path, **kwargs)


def _json_safe(obj):
    return json.loads(json.dumps(obj, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


def save_bundle(bundle, path, write_json=True):
    """Write ``<tag>_bundle.pt`` (+ ``.json`` mirror of ``meta``). Returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = _json_safe(bundle.meta)
    meta["format"] = BUNDLE_FORMAT
    meta["format_version"] = BUNDLE_VERSION
    meta["param_space"] = bundle.param_space.to_dict()
    if bundle.protocol is not None:
        meta["protocol"] = bundle.protocol.to_dict()
    if bundle.estimator is None or bundle.theta_sample is None or bundle.x_sample is None:
        raise ValueError("A bundle needs its estimator and theta/x samples to be saved")
    payload = {"meta": meta,
               "protocol_currents": (torch.as_tensor(bundle.protocol.currents, dtype=torch.float64)
                                     if bundle.protocol is not None else torch.zeros(0)),
               "estimator_state_dict": {k: v.detach().cpu() for k, v in bundle.estimator.state_dict().items()},
               "theta_sample": torch.as_tensor(bundle.theta_sample, dtype=torch.float32).cpu(),
               "x_sample": torch.as_tensor(bundle.x_sample, dtype=torch.float32).cpu()}
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    if write_json:
        jpath = path.with_suffix(".json")
        with open(jpath, "w") as f:
            json.dump(meta, f, indent=2)
    return path


def load_bundle(path, device="cpu"):
    """Load a bundle saved by :func:`save_bundle` (``weights_only=True``)."""
    from sbi.inference import DirectPosterior
    from sbi.neural_nets import posterior_nn

    payload = torch.load(str(path), map_location=device, weights_only=True)
    meta = payload["meta"]
    if meta.get("format") != BUNDLE_FORMAT:
        raise ValueError(f"{path} is not an sNMO posterior bundle")
    if int(meta.get("format_version", 0)) > BUNDLE_VERSION:
        raise ValueError(f"{path} has bundle format v{meta['format_version']}; this sNMO reads <= v{BUNDLE_VERSION}")
    ps = ParamSpace.from_dict(meta["param_space"])
    protocol = None
    if meta.get("protocol"):
        protocol = StimulusProtocol.from_dict(meta["protocol"], currents=payload["protocol_currents"].cpu().numpy())
    kw = {k: meta["estimator_kwargs"][k] for k in _ESTIMATOR_KEYS if k in meta["estimator_kwargs"]}
    th, xs = payload["theta_sample"].to(device), payload["x_sample"].to(device)
    net = posterior_nn(**kw)(th, xs)
    net.load_state_dict(payload["estimator_state_dict"])
    net.to(device)
    net.eval()
    posterior = DirectPosterior(net, ps.prior(device), device=device)
    return PosteriorBundle(posterior, ps, protocol, meta=meta, estimator=net, theta_sample=th, x_sample=xs)


def export_legacy_pickles(bundle, prefix):
    """Write ``<prefix>_post.pkl`` / ``_dens_est.pkl`` / ``_prior.pkl`` (refused with log-scaled params)."""
    if bundle.param_space.log_mask.any():
        raise ValueError("Legacy pickles cannot represent log-scaled parameters "
                         f"({bundle.param_space.log_names}); set prior.log_scale to [] or use the .pt bundle")
    prefix = str(prefix)
    with open(f"{prefix}_post.pkl", "wb") as f:
        pickle.dump(bundle.posterior, f)
    with open(f"{prefix}_dens_est.pkl", "wb") as f:
        pickle.dump(bundle.estimator, f)
    with open(f"{prefix}_prior.pkl", "wb") as f:
        pickle.dump(bundle.prior, f)
    return [f"{prefix}_post.pkl", f"{prefix}_dens_est.pkl", f"{prefix}_prior.pkl"]


_LEGACY_HINT = ("Posterior pickles from sbi 0.21 (e.g. ADIF_posterior_post.pkl) do not load on modern sbi. Rebuild "
                "from the saved simulations instead: python -m sNMO.create_posterior build --from-sims "
                "<path/to/TAG> --set features.name=legacy (reads TAG_theta_ds.npy / TAG_res_ds.npy).")


def load_legacy_pickles(post_pkl, fallback_space=None):
    """Load a ``*_post.pkl`` (+ ``_prior.pkl``) written by :func:`export_legacy_pickles`.

    ``fallback_space`` supplies parameter names/units (theta == physical for
    legacy pickles). A ``<prefix>_bundle.json`` next to the pickle is used if present.
    """
    post_pkl = str(post_pkl)
    try:
        with open(post_pkl, "rb") as f:
            posterior = pickle.load(f)
    except FileNotFoundError:
        raise
    except Exception as exc:
        raise RuntimeError(f"Could not unpickle {post_pkl}: {type(exc).__name__}: {exc}. {_LEGACY_HINT}") from exc
    prefix = post_pkl[: -len("_post.pkl")] if post_pkl.endswith("_post.pkl") else os.path.splitext(post_pkl)[0]
    meta = {}
    side = Path(f"{prefix}_bundle.json")
    if side.exists():
        with open(side) as f:
            meta = json.load(f)
    ps = None
    if meta.get("param_space"):
        ps = ParamSpace.from_dict(meta["param_space"])
    elif fallback_space is not None:
        ps = fallback_space
    if ps is None:
        prior = getattr(posterior, "prior", None)
        low = getattr(getattr(prior, "base_dist", prior), "low", None)
        if low is None:
            raise ValueError(f"{post_pkl}: no parameter names available; pass fallback_space")
        from .params import ParamSpec
        high = prior.base_dist.high
        ps = ParamSpace([ParamSpec(f"p{i}", float(lo), float(hi), "1")
                         for i, (lo, hi) in enumerate(zip(low.tolist(), high.tolist()))])
    if ps.log_mask.any():
        raise ValueError(f"{post_pkl}: legacy pickles are in physical units but the parameter space has log-scaled "
                         f"parameters {ps.log_names}")
    protocol = StimulusProtocol.from_dict(meta["protocol"]) if meta.get("protocol", {}).get("source", {}).get(
        "type") == "steps" else None
    meta.setdefault("legacy_pickle", post_pkl)
    return PosteriorBundle(posterior, ps, protocol, meta=meta)


def _find_in_dir(d):
    bundles = sorted(Path(d).glob("*_bundle.pt"))
    if len(bundles) == 1:
        return bundles[0]
    if len(bundles) > 1:
        raise ValueError(f"{d} holds several bundles; pass one explicitly: {[b.name for b in bundles]}")
    posts = sorted(Path(d).glob("*_post.pkl"))
    if len(posts) == 1:
        return posts[0]
    if len(posts) > 1:
        raise ValueError(f"{d} holds several *_post.pkl files; pass one explicitly: {[p.name for p in posts]}")
    raise FileNotFoundError(f"No *_bundle.pt or *_post.pkl in {d}")


def load_posterior_any(obj, fallback_space=None, device="cpu"):
    """Accept a :class:`PosteriorBundle`, a ``.pt`` bundle, a ``*_post.pkl``, a directory, or a posterior object."""
    if isinstance(obj, PosteriorBundle):
        return obj
    if isinstance(obj, (str, os.PathLike)):
        p = Path(obj)
        if p.is_dir():
            p = _find_in_dir(p)
        if not p.exists():
            raise FileNotFoundError(f"Posterior not found: {obj}")
        if p.suffix == ".pt":
            return load_bundle(p, device=device)
        if p.suffix == ".pkl":
            return load_legacy_pickles(p, fallback_space=fallback_space)
        if p.suffix == ".json" and p.name.endswith("_bundle.json"):
            return load_bundle(p.with_suffix(".pt"), device=device)
        raise ValueError(f"Don't know how to load a posterior from {p}")
    if hasattr(obj, "sample") and hasattr(obj, "log_prob"):
        if fallback_space is None:
            raise ValueError("Wrapping a raw posterior object needs fallback_space")
        return PosteriorBundle(obj, fallback_space)
    raise TypeError(f"Cannot load a posterior from {type(obj).__name__}")
