"""Parameter spaces for amortized posteriors.

A :class:`ParamSpace` is an ordered list of :class:`ParamSpec` (name, physical
bounds, Brian2 unit name, log flag) plus optional fixed parameters.

Two coordinate systems are used throughout ``sbi_tools``:

* **physical**: values in the constraint units (e.g. ``C`` in pF), exactly as
  in ``optimizer_settings.json``. Saved ``theta.npy`` files are always physical.
* **theta**: the space the prior and the density estimator live in. It equals
  physical space, except that log-scaled parameters are stored as ``log10``.
  The prior is therefore always a plain box (``BoxUniform``).

Everything here is numpy-only; torch/sbi are imported lazily by :meth:`prior`.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

__all__ = ["ParamSpec", "ParamSpace", "resolve_unit", "DEFAULT_LOG_RATIO_THRESHOLD"]

#: ``log_scale="auto"`` puts a parameter on a log10 axis when ``low > 0`` and
#: ``high / low`` is at least this ratio.
DEFAULT_LOG_RATIO_THRESHOLD = 50.0

# Short SI base symbols -> brian2 full base-unit names, so "pS" -> "psiemens".
_SHORT_BASES = {"S": "siemens", "A": "amp", "V": "volt", "F": "farad", "s": "second",
                "Ohm": "ohm", "ohm": "ohm", "Hz": "hertz", "m": "metre", "M": "molar"}
_SI_PREFIXES = ("y", "z", "a", "f", "p", "n", "u", "m", "c", "d", "da", "h", "k", "M", "G", "T", "P", "E", "Z", "Y")
_DIMENSIONLESS_NAMES = {"", "1", "dimensionless", "none", "None", "unitless"}


def _is_unit_like(obj):
    from brian2.units.fundamentalunits import Quantity
    return isinstance(obj, Quantity)


def resolve_unit(name):
    """Resolve a unit name (``"pF"``, ``"ms"``, ``"pS"``, ``"1"``) to a Brian2 unit.

    Lookup order: the ``brian2`` top-level namespace, then
    ``brian2.units.allunits``, then a short-form expansion (``pS`` -> ``psiemens``).
    ``""``, ``"1"`` and ``"dimensionless"`` give a dimensionless unit.

    Raises
    ------
    ValueError
        If the name cannot be resolved.
    """
    if _is_unit_like(name):
        return name
    if not isinstance(name, str):
        raise ValueError(f"Unit must be a string, got {type(name).__name__}: {name!r}")
    s = name.strip()
    if s in _DIMENSIONLESS_NAMES:
        from brian2.units.fundamentalunits import Unit
        return Unit(1)
    import brian2
    from brian2.units import allunits

    for ns in (brian2, allunits):
        u = getattr(ns, s, None)
        if u is not None and _is_unit_like(u):
            return u
    for short, full in _SHORT_BASES.items():
        if s.endswith(short):
            prefix = s[: -len(short)]
            if prefix in _SI_PREFIXES:
                for ns in (brian2, allunits):
                    u = getattr(ns, prefix + full, None)
                    if u is not None and _is_unit_like(u):
                        return u
    raise ValueError(f"Unknown unit {name!r} (not found in brian2 or brian2.units.allunits)")


@dataclass(frozen=True)
class ParamSpec:
    """One free parameter: physical bounds ``[low, high]`` in ``unit``; ``log`` means a log10 axis."""

    name: str
    low: float
    high: float
    unit: str
    log: bool = False

    @property
    def theta_low(self):
        return math.log10(self.low) if self.log else self.low

    @property
    def theta_high(self):
        return math.log10(self.high) if self.log else self.high

    def unit_object(self):
        return resolve_unit(self.unit)


class ParamSpace:
    """Ordered free parameters plus fixed (held-constant) parameters.

    Parameters
    ----------
    specs : iterable of ParamSpec
        Free parameters, in theta-column order.
    fixed : dict, optional
        ``{name: [value, unit]}`` parameters held constant during simulation.
    """

    def __init__(self, specs, fixed=None):
        self.specs = list(specs)
        names = [s.name for s in self.specs]
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate parameter names: {names}")
        for s in self.specs:
            if not (np.isfinite(s.low) and np.isfinite(s.high) and s.low < s.high):
                raise ValueError(f"Bad bounds for {s.name}: [{s.low}, {s.high}] (need finite low < high)")
            if s.log and s.low <= 0:
                raise ValueError(f"Log-scaled parameter {s.name} needs low > 0, got {s.low}")
        self.fixed = {}
        for k, v in (fixed or {}).items():
            if k in names:
                raise ValueError(f"Parameter {k!r} is both free and fixed")
            value, unit = _parse_fixed(k, v)
            self.fixed[k] = (value, unit)

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    @classmethod
    def from_constraints(cls, block, log_scale=(), fixed=None, log_ratio_threshold=None):
        """Build from a legacy constraint block ``{p: [lo, hi], ..., "units": [...]}``.

        Parameters
        ----------
        block : dict
            Legacy-format constraints (as in ``optimizer_settings.json``).
            Key order defines the theta column order.
        log_scale : "auto", iterable of str, bool or None
            ``"auto"`` (or True) log-scales every parameter with ``low > 0``
            and ``high/low >= log_ratio_threshold``; an iterable names the
            log-scaled parameters explicitly; ``()``/None/False disables it.
        fixed : dict, optional
            ``{name: [value, unit]}``. A fixed name that is also in ``block``
            is removed from the free parameters.
        log_ratio_threshold : float, optional
            Ratio for ``"auto"``; default :data:`DEFAULT_LOG_RATIO_THRESHOLD`.
        """
        block = dict(block)
        units = list(block.pop("units", []))
        names = list(block.keys())
        if len(units) != len(names):
            raise ValueError(f"units-length: {len(names)} parameters but {len(units)} units "
                             f"(params={names}, units={units})")
        fixed = dict(fixed or {})
        auto = log_scale is True or (isinstance(log_scale, str) and log_scale == "auto")
        if isinstance(log_scale, str) and not auto:
            explicit = {log_scale}
        elif auto or log_scale in (None, False):
            explicit = set()
        else:
            explicit = set(log_scale)
        unknown = explicit - set(names)
        if unknown:
            raise ValueError(f"log_scale names unknown parameters: {sorted(unknown)}")
        thr = DEFAULT_LOG_RATIO_THRESHOLD if log_ratio_threshold is None else float(log_ratio_threshold)
        specs = []
        for name, unit in zip(names, units):
            if name in fixed:
                continue
            bounds = block[name]
            if len(bounds) != 2:
                raise ValueError(f"Bounds for {name} must be [low, high], got {bounds!r}")
            lo, hi = float(bounds[0]), float(bounds[1])
            if auto:
                log = lo > 0 and hi / lo >= thr
            else:
                log = name in explicit
            specs.append(ParamSpec(name, lo, hi, str(unit), bool(log)))
        return cls(specs, fixed)

    @classmethod
    def from_dict(cls, d):
        specs = [ParamSpec(**p) for p in d["params"]]
        return cls(specs, d.get("fixed") or {})

    def to_dict(self):
        """JSON-safe description (used in bundle metadata)."""
        return {"params": [asdict(s) for s in self.specs],
                "fixed": {k: [v, u] for k, (v, u) in self.fixed.items()}}

    def to_constraints(self):
        """Legacy constraint block of the free parameters, ``units`` last."""
        out = {s.name: [s.low, s.high] for s in self.specs}
        out["units"] = [s.unit for s in self.specs]
        return out

    # ------------------------------------------------------------------
    # Basic properties
    # ------------------------------------------------------------------
    def __len__(self):
        return len(self.specs)

    @property
    def dim(self):
        return len(self.specs)

    @property
    def names(self):
        return [s.name for s in self.specs]

    @property
    def units(self):
        return [s.unit for s in self.specs]

    @property
    def log_mask(self):
        return np.array([s.log for s in self.specs], dtype=bool)

    @property
    def log_names(self):
        return [s.name for s in self.specs if s.log]

    @property
    def low(self):
        return np.array([s.low for s in self.specs], dtype=float)

    @property
    def high(self):
        return np.array([s.high for s in self.specs], dtype=float)

    @property
    def theta_low(self):
        return np.array([s.theta_low for s in self.specs], dtype=float)

    @property
    def theta_high(self):
        return np.array([s.theta_high for s in self.specs], dtype=float)

    def index(self, name):
        return self.names.index(name)

    def __repr__(self):
        body = ", ".join(f"{s.name}[{s.low:g},{s.high:g}]{s.unit}{'(log)' if s.log else ''}" for s in self.specs)
        fx = f"; fixed={ {k: v for k, v in self.fixed.items()} }" if self.fixed else ""
        return f"ParamSpace({body}{fx})"

    def __eq__(self, other):
        return isinstance(other, ParamSpace) and self.to_dict() == other.to_dict()

    def __hash__(self):
        return hash(repr(self))

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_prior_cache", None)
        return state

    # ------------------------------------------------------------------
    # Conversions
    # ------------------------------------------------------------------
    def to_theta(self, phys):
        """Physical -> theta (log10 on log columns). Accepts ``(d,)`` or ``(n, d)``."""
        phys = np.asarray(phys, dtype=float)
        self._check_last_dim(phys)
        theta = phys.copy()
        m = self.log_mask
        if m.any():
            with np.errstate(divide="ignore", invalid="ignore"):
                theta[..., m] = np.log10(phys[..., m])
        return theta

    def to_physical(self, theta):
        """Theta -> physical (10**x on log columns). Accepts numpy arrays or torch tensors."""
        if hasattr(theta, "detach"):
            theta = theta.detach().cpu().numpy()
        theta = np.asarray(theta, dtype=float)
        self._check_last_dim(theta)
        phys = theta.copy()
        m = self.log_mask
        if m.any():
            phys[..., m] = np.power(10.0, theta[..., m])
        return phys

    def sample_theta(self, n, rng=None):
        """``(n, d)`` uniform draws from the theta box (numpy only)."""
        rng = np.random.default_rng(rng)
        return rng.uniform(self.theta_low, self.theta_high, size=(int(n), self.dim))

    def sample_physical(self, n, rng=None):
        return self.to_physical(self.sample_theta(n, rng))

    def in_bounds(self, phys, rtol=1e-6):
        """Boolean mask (per row) of physical values inside the bounds (with a small tolerance)."""
        phys = np.atleast_2d(np.asarray(phys, dtype=float))
        span = self.high - self.low
        lo = self.low - rtol * span
        hi = self.high + rtol * span
        return np.all((phys >= lo) & (phys <= hi), axis=-1)

    def prior(self, device="cpu"):
        """Lazy ``BoxUniform`` over the theta box (imports torch/sbi on first call)."""
        cache = getattr(self, "_prior_cache", None)
        if cache is not None and cache[0] == str(device):
            return cache[1]
        import torch
        from sbi.utils import BoxUniform
        p = BoxUniform(low=torch.as_tensor(self.theta_low, dtype=torch.float32),
                       high=torch.as_tensor(self.theta_high, dtype=torch.float32), device=str(device))
        self._prior_cache = (str(device), p)
        return p

    def unit_objects(self):
        """Brian2 unit objects in column order (replaces ``globals()[x]`` lookups)."""
        return [resolve_unit(u) for u in self.units]

    def to_quantities(self, phys):
        """``{name: Quantity}`` from physical values (``(d,)`` or ``(n, d)``)."""
        phys = np.asarray(phys, dtype=float)
        self._check_last_dim(phys)
        return {name: phys[..., j] * u for j, (name, u) in enumerate(zip(self.names, self.unit_objects()))}

    def fixed_quantities(self):
        """``{name: Quantity}`` for the fixed parameters."""
        return {k: v * resolve_unit(u) for k, (v, u) in self.fixed.items()}

    def same_names(self, other):
        return self.names == other.names

    def bounds_close(self, other, rtol=1e-6):
        return (self.names == other.names
                and np.allclose(self.low, other.low, rtol=rtol, atol=0)
                and np.allclose(self.high, other.high, rtol=rtol, atol=0)
                and self.units == other.units
                and list(self.log_mask) == list(other.log_mask))

    def _check_last_dim(self, arr):
        if arr.shape[-1] != self.dim:
            raise ValueError(f"Expected last dimension {self.dim} ({self.names}), got shape {arr.shape}")


def _parse_fixed(name, v):
    """Accept ``[value, unit]``, ``(value, unit)``, a bare number (dimensionless) or a Quantity."""
    if _is_unit_like(v) and not isinstance(v, str):
        raise ValueError(f"Fixed parameter {name!r}: give [value, unit_name] (JSON-safe), not a Quantity")
    if isinstance(v, (int, float)):
        return float(v), "1"
    if isinstance(v, (list, tuple)) and len(v) == 2:
        value, unit = v
        resolve_unit(unit)  # validate early
        return float(value), str(unit)
    raise ValueError(f"Fixed parameter {name!r} must be [value, unit], got {v!r}")
