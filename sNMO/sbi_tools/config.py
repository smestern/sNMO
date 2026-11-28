"""Posterior-builder configuration and model references.

* :func:`load_config` deep-merges user config onto the packaged
  ``posterior_config.json``. Unknown keys raise, so typos fail loudly.
* :func:`apply_override` handles ``--set a.b=value`` (value parsed as JSON,
  falling back to a plain string).
* :func:`resolve_model` turns a built-in name, a ``"pkg.mod:ATTR"`` path, or
  an inline JSON dict into something ``brian2_model`` accepts.
  :func:`model_to_json` / :func:`model_from_json` give a JSON-safe form for
  hashing, bundle metadata, and shipping models to worker processes.
"""
from __future__ import annotations

import copy
import importlib
import json
import os

__all__ = ["DEFAULT_CONFIG_PATH", "default_config", "load_config", "deep_merge", "apply_override",
           "resolve_model", "model_to_json", "model_from_json", "model_label", "resolve_constraints",
           "equations_to_str", "load_optimizer_settings"]

_PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG_PATH = os.path.join(_PKG_DIR, "posterior_config.json")
OPTIMIZER_SETTINGS_PATH = os.path.join(_PKG_DIR, "optimizer_settings.json")

#: Dotted keys whose value is free-form (replaced wholesale, keys not checked).
FREEFORM_KEYS = {"model", "prior.constraints", "prior.fixed", "features.kwargs"}


def default_config():
    with open(DEFAULT_CONFIG_PATH) as f:
        return json.load(f)


def deep_merge(base, override, _path=""):
    """Return ``base`` updated with ``override``; unknown keys raise ``KeyError``."""
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        dotted = f"{_path}{k}"
        if k not in out:
            raise KeyError(f"Unknown config key {dotted!r}; valid keys here: {sorted(out)}")
        if dotted in FREEFORM_KEYS or not isinstance(out[k], dict) or not isinstance(v, dict):
            out[k] = copy.deepcopy(v)
        else:
            out[k] = deep_merge(out[k], v, _path=dotted + ".")
    return out


def _parse_value(raw):
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return raw


def apply_override(cfg, item):
    """Apply one ``"a.b.c=value"`` override in place (value parsed as JSON if possible)."""
    if "=" not in item:
        raise ValueError(f"Override must look like key.sub=value, got {item!r}")
    key, raw = item.split("=", 1)
    parts = key.strip().split(".")
    node = cfg
    for i, p in enumerate(parts[:-1]):
        dotted = ".".join(parts[: i + 1])
        if not isinstance(node, dict) or p not in node:
            raise KeyError(f"Unknown config key {dotted!r}")
        if dotted in FREEFORM_KEYS:
            node = node.setdefault(p, {})
            continue
        node = node[p]
    last = parts[-1]
    parent = ".".join(parts[:-1])
    if not isinstance(node, dict):
        raise KeyError(f"Cannot set {key!r}: {parent!r} is not a section")
    if last not in node and parent not in FREEFORM_KEYS:
        raise KeyError(f"Unknown config key {key!r}; valid keys here: {sorted(node)}")
    node[last] = _parse_value(raw)
    return cfg


def load_config(config=None, overrides=None):
    """Default config, merged with ``config`` (dict or JSON path), then ``overrides``."""
    cfg = default_config()
    if config is not None:
        if isinstance(config, (str, os.PathLike)):
            with open(config) as f:
                config = json.load(f)
        cfg = deep_merge(cfg, config)
    for item in overrides or []:
        apply_override(cfg, item)
    return cfg


# ----------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------

def _builtin_models():
    from ..b2_model import models
    return {k: v for k, v in vars(models).items() if isinstance(v, dict) and "eqs" in v and not k.startswith("_")}


def _unit_str(u):
    from brian2.units.fundamentalunits import DIMENSIONLESS
    from .params import resolve_unit
    if isinstance(u, str):          # already JSON form; just validate
        resolve_unit(u)
        return u
    if getattr(u, "dim", None) is DIMENSIONLESS or getattr(u, "dim", None) == DIMENSIONLESS:
        return "1"
    s = str(u)
    try:
        if resolve_unit(s).dim == u.dim and float(resolve_unit(s) / u) == 1.0:
            return s
    except Exception:
        pass
    return repr(u)


def equations_to_str(eqs):
    """Serialize ``Equations`` to a string that ``Equations()`` parses back identically.

    (``str(Equations)`` writes units as dimensions such as ``V``, which the
    parser rejects.)
    """
    from brian2.units.fundamentalunits import DIMENSIONLESS, get_unit

    lines = []
    for eq in eqs.ordered:
        if eq.var_type == "boolean":
            u = "boolean"
        elif eq.var_type == "integer":
            u = "integer"
        elif eq.dim == DIMENSIONLESS:
            u = "1"
        else:
            u = repr(get_unit(eq.dim))
        fl = f" ({', '.join(eq.flags)})" if eq.flags else ""
        if eq.type == "differential equation":
            lines.append(f"d{eq.varname}/dt = {eq.expr} : {u}{fl}")
        elif eq.type == "subexpression":
            lines.append(f"{eq.varname} = {eq.expr} : {u}{fl}")
        else:
            lines.append(f"{eq.varname} : {u}{fl}")
    return "\n".join(lines)


def _quantity_code(q):
    """A Brian2 expression string for a scalar Quantity, e.g. ``0.002*second``."""
    from brian2.units.fundamentalunits import get_unit
    u = get_unit(q.dim)
    return f"{float(q / u)!r}*{u!r}"


def model_to_json(model):
    """JSON-safe description of a model (name, ``pkg.mod:ATTR`` ref, or dict)."""
    if isinstance(model, str):
        if model in _builtin_models():
            return {"builtin": model}
        if ":" in model:
            return {"ref": model}
        raise ValueError(f"Unknown model {model!r}: not a built-in ({sorted(_builtin_models())}) "
                         f"and not a 'pkg.mod:ATTR' reference")
    if isinstance(model, dict) and ("builtin" in model or "ref" in model):
        return dict(model)
    if hasattr(model, "_model"):
        model = model._model
    if not isinstance(model, dict):
        raise TypeError(f"Cannot serialize model of type {type(model).__name__}")
    from ..b2_model.models import validate_model_dict
    md = validate_model_dict(model)
    eqs = md["eqs"]
    eqs_str = eqs if isinstance(eqs, str) else equations_to_str(eqs)
    refr = md["refractory"]
    if not isinstance(refr, (str, bool)) and refr is not None:
        refr = _quantity_code(refr)
    out = {"eqs": eqs_str, "threshold": md["threshold"], "reset": md["reset"], "refractory": refr,
           "method": md["method"], "input_var": md["input_var"], "input_unit": _unit_str(md["input_unit"]),
           "output_var": md["output_var"], "output_unit": _unit_str(md["output_unit"]),
           "record_vars": list(md["record_vars"]),
           "init_var": {k: (v if isinstance(v, (str, int, float)) else _quantity_code(v))
                        for k, v in (md.get("init_var") or {}).items()}}
    return json.loads(json.dumps(out))


def model_from_json(d):
    """Inverse of :func:`model_to_json`: a built-in name or a model dict."""
    if isinstance(d, str):
        return resolve_model(d)
    if "builtin" in d:
        return d["builtin"]
    if "ref" in d:
        return resolve_model(d["ref"])
    from brian2 import Equations
    from .params import resolve_unit
    md = dict(d)
    md["eqs"] = Equations(md["eqs"]) if isinstance(md["eqs"], str) else md["eqs"]
    for k in ("input_unit", "output_unit"):
        if isinstance(md.get(k), str):
            md[k] = resolve_unit(md[k])
    return md


def resolve_model(spec):
    """Built-in name, ``"pkg.mod:ATTR"``, inline JSON dict, or model dict -> brian2_model-compatible spec."""
    if isinstance(spec, str):
        if spec in _builtin_models():
            return spec
        if ":" in spec:
            mod, attr = spec.split(":", 1)
            obj = importlib.import_module(mod)
            for part in attr.split("."):
                obj = getattr(obj, part)
            if callable(obj) and not isinstance(obj, dict):
                obj = obj()
            if not isinstance(obj, dict):
                raise TypeError(f"{spec} must be (or return) a model dict, got {type(obj).__name__}")
            return obj
        raise ValueError(f"Unknown model {spec!r}: use a built-in ({sorted(_builtin_models())}), "
                         f"'pkg.mod:ATTR', or an inline dict")
    if isinstance(spec, dict):
        if "builtin" in spec or "ref" in spec or isinstance(spec.get("eqs"), str):
            return model_from_json(spec)
        return spec
    raise TypeError(f"Cannot resolve model from {type(spec).__name__}")


def model_label(spec):
    """Short human label: the built-in name, the ref, or 'custom'."""
    if isinstance(spec, str):
        return spec
    if isinstance(spec, dict):
        return spec.get("builtin") or spec.get("ref") or "custom"
    return "custom"


def load_optimizer_settings(path=None):
    with open(path or OPTIMIZER_SETTINGS_PATH) as f:
        return json.load(f)


def resolve_constraints(prior_cfg, model_spec):
    """Constraint block for the ``prior`` config section.

    ``prior.constraints`` is ``"optimizer_settings"`` (reads
    ``constraints[<model name>]`` from ``optimizer_settings_path`` or the
    packaged file) or an inline legacy block. Custom models need an inline block.
    """
    c = prior_cfg.get("constraints", "optimizer_settings")
    if isinstance(c, dict):
        return copy.deepcopy(c)
    if c != "optimizer_settings":
        raise ValueError(f"prior.constraints must be 'optimizer_settings' or an inline block, got {c!r}")
    name = model_spec if isinstance(model_spec, str) else (model_spec or {}).get("builtin")
    if not name or ":" in str(name):
        raise ValueError("Custom models need an inline prior.constraints block "
                         "({param: [lo, hi], ..., 'units': [...]})")
    settings = load_optimizer_settings(prior_cfg.get("optimizer_settings_path"))
    try:
        return copy.deepcopy(settings["constraints"][name])
    except KeyError:
        raise KeyError(f"No constraints for model {name!r} in optimizer settings "
                       f"(available: {sorted(settings.get('constraints', {}))})") from None
