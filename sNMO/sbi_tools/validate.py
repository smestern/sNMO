"""Pre-flight check of parameter constraints against a model's equations.

Catches constraint blocks that would silently produce a broken prior, for
example a unit with the wrong dimension, a constraint on a subexpression (it
would be ignored), or a parameter left at Brian2's default of 0 that the
equations divide by.

Errors
    ``units-length``, ``unknown-param``, ``not-a-parameter``, ``bad-unit``,
    ``dim-mismatch``, ``bad-bounds``, ``log-nonpositive``,
    ``unconstrained-zero-div``
Warnings
    ``unconstrained`` (left at the default of 0), ``unused`` (constrained but
    not referenced anywhere), ``euler-stiff`` (time-constant lower bound below
    2 * dt with an explicit integrator)
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import numpy as np

from .params import DEFAULT_LOG_RATIO_THRESHOLD, ParamSpace, resolve_unit

__all__ = ["Issue", "validate_constraints", "raise_for_issues", "format_issues",
           "ERROR", "WARNING", "ERROR_CODES", "WARNING_CODES"]

logger = logging.getLogger(__name__)

ERROR = "error"
WARNING = "warning"
ERROR_CODES = ("units-length", "unknown-param", "not-a-parameter", "bad-unit", "dim-mismatch",
               "bad-bounds", "log-nonpositive", "unconstrained-zero-div")
WARNING_CODES = ("unconstrained", "unused", "euler-stiff")
_EXPLICIT_METHODS = {"euler", "heun", "rk2", "rk4", "milstein"}


@dataclass(frozen=True)
class Issue:
    """One validation finding."""

    level: str
    code: str
    param: str | None
    message: str

    @property
    def is_error(self):
        return self.level == ERROR

    def __str__(self):
        where = f" [{self.param}]" if self.param else ""
        return f"{self.level.upper():7s} {self.code}{where}: {self.message}"


def _resolve_model(model):
    """Return ``(validated model dict, Equations)`` for a name, dict, or brian2_model."""
    from brian2 import Equations
    from ..b2_model import models

    if isinstance(model, str):
        if not hasattr(models, model) or not isinstance(getattr(models, model), dict):
            raise ValueError(f"Unknown built-in model {model!r}")
        raw = getattr(models, model)
    elif hasattr(model, "_model"):
        raw = model._model
    elif isinstance(model, dict):
        raw = model
    else:
        raise ValueError(f"Model must be a name, dict or brian2_model, not {type(model).__name__}")
    md = models.validate_model_dict(raw)
    eqs = md["eqs"]
    if isinstance(eqs, str):
        eqs = Equations(eqs)
    return md, eqs


def _statement_rhs(code):
    """Right-hand sides of ``a = b; c += d`` style statements."""
    out = []
    for stmt in re.split(r"[;\n]", code or ""):
        if "=" in stmt:
            out.append(stmt.split("=", 1)[1])
    return out


def _model_expressions(md, eqs):
    exprs = [str(eq.expr) for eq in eqs.values() if eq.expr is not None]
    if isinstance(md.get("threshold"), str):
        exprs.append(md["threshold"])
    if isinstance(md.get("reset"), str):
        exprs.extend(_statement_rhs(md["reset"]))
    if isinstance(md.get("refractory"), str):
        exprs.append(md["refractory"])
    return exprs


def _used_identifiers(md, eqs):
    from brian2.utils.stringtools import get_identifiers

    used = set()
    for eq in eqs.values():
        if eq.expr is not None:
            used |= set(eq.identifiers)
    for key in ("threshold", "reset", "refractory"):
        if isinstance(md.get(key), str):
            used |= get_identifiers(md[key])
    for v in (md.get("init_var") or {}).values():
        if isinstance(v, str):
            used |= get_identifiers(v)
    return used


def _dynamics_identifiers(eqs):
    """Identifiers reachable from the differential equations (through subexpressions)."""
    subexpr = {name: eqs[name] for name in eqs.subexpr_names}
    seen = set()
    frontier = set()
    for name in eqs.diff_eq_names:
        frontier |= set(eqs[name].identifiers)
    while frontier:
        ident = frontier.pop()
        if ident in seen:
            continue
        seen.add(ident)
        if ident in subexpr and subexpr[ident].expr is not None:
            frontier |= set(subexpr[ident].identifiers) - seen
    return seen


def _zero_div_expression(name, exprs):
    """First expression that becomes zoo/nan/oo when ``name`` is 0, or None."""
    import sympy
    from brian2.parsing.sympytools import str_to_sympy

    for s in exprs:
        try:
            e = str_to_sympy(s)
        except Exception:  # pragma: no cover - unparsable expressions are not our concern
            continue
        syms = [x for x in e.free_symbols if x.name == name]
        if not syms:
            continue
        try:
            r = e.subs({syms[0]: 0})
        except Exception:  # pragma: no cover
            continue
        if r.has(sympy.zoo, sympy.nan, sympy.oo, -sympy.oo):
            return s
    return None


def _entries_from_block(block, log_scale, log_ratio_threshold, issues):
    """Parse a legacy block into ``(name, lo, hi, unit_or_None, log)`` entries (never raises)."""
    block = dict(block)
    units = list(block.pop("units", []))
    names = list(block.keys())
    units_ok = len(units) == len(names)
    if not units_ok:
        issues.append(Issue(ERROR, "units-length", None,
                            f"{len(names)} parameters but {len(units)} units; units are matched by "
                            f"position, so every unit check is skipped. params={names} units={units}"))
    auto = log_scale is True or log_scale == "auto"
    if isinstance(log_scale, str) and not auto:
        explicit = {log_scale}
    elif auto or log_scale in (None, False):
        explicit = set()
    else:
        explicit = set(log_scale)
    for name in sorted(explicit - set(names)):
        issues.append(Issue(ERROR, "unknown-param", name, "listed in log_scale but not constrained"))
    thr = DEFAULT_LOG_RATIO_THRESHOLD if log_ratio_threshold is None else float(log_ratio_threshold)
    entries = []
    for i, name in enumerate(names):
        unit = units[i] if units_ok else None
        try:
            lo, hi = (float(x) for x in block[name])
        except Exception:
            issues.append(Issue(ERROR, "bad-bounds", name, f"bounds must be [low, high] numbers, got {block[name]!r}"))
            continue
        log = (lo > 0 and hi / lo >= thr) if auto else (name in explicit)
        entries.append((name, lo, hi, unit, log))
    return entries


def validate_constraints(model_dict, constraints=None, *, param_space=None, fixed=None, log_scale=(),
                         sim_dt_ms=0.1, log_ratio_threshold=None):
    """Check a constraint block (or ParamSpace) against a model's equations.

    Parameters
    ----------
    model_dict : str, dict or brian2_model
        Built-in model name, model dict, or model instance.
    constraints : dict, optional
        Legacy block ``{p: [lo, hi], ..., "units": [...]}``.
    param_space : ParamSpace, optional
        Used instead of ``constraints`` when given (its fixed params are checked too).
    fixed : dict, optional
        Extra ``{name: [value, unit]}`` held-constant parameters.
    log_scale : "auto", iterable of str, or None
        Log-scaled parameters (only used with ``constraints``).
    sim_dt_ms : float
        Integration timestep, for the ``euler-stiff`` check.

    Returns
    -------
    list of Issue
        Errors first, then warnings.
    """
    from brian2 import second

    issues = []
    md, eqs = _resolve_model(model_dict)

    if param_space is not None:
        entries = [(s.name, s.low, s.high, s.unit, s.log) for s in param_space.specs]
        fixed_items = {k: list(v) for k, v in param_space.fixed.items()}
    elif constraints is not None:
        entries = _entries_from_block(constraints, log_scale, log_ratio_threshold, issues)
        fixed_items = {}
    else:
        entries, fixed_items = [], {}
    for k, v in (fixed or {}).items():
        fixed_items[k] = list(v) if isinstance(v, (list, tuple)) else [v, "1"]

    params = set(eqs.parameter_names)
    states = set(eqs.diff_eq_names)
    defined = set(eqs.names)
    used = _used_identifiers(md, eqs)
    dyn = _dynamics_identifiers(eqs)
    explicit_method = str(md.get("method", "euler")).lower() in _EXPLICIT_METHODS
    free_names = {e[0] for e in entries}

    def check_name_and_unit(name, unit):
        """Shared structural checks; returns the resolved unit or None (False if the name is bad)."""
        if name not in defined:
            issues.append(Issue(ERROR, "unknown-param", name, "not defined in the model equations"))
            return False
        if name not in params:
            kind = "a state variable" if name in states else "a subexpression"
            issues.append(Issue(ERROR, "not-a-parameter", name,
                                f"is {kind}, not a parameter, so setting it has no effect; "
                                f"constrain the parameters it is computed from instead"))
            return False
        if unit is None:
            return None
        try:
            u = resolve_unit(unit)
        except ValueError as exc:
            issues.append(Issue(ERROR, "bad-unit", name, str(exc)))
            return None
        if u.dim != eqs[name].dim:
            issues.append(Issue(ERROR, "dim-mismatch", name,
                                f"unit {unit!r} has dimension {u.dim} but the model declares {eqs[name].dim}"))
            return None
        return u

    for name, lo, hi, unit, log in entries:
        u = check_name_and_unit(name, unit)
        if u is False:
            continue
        if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
            issues.append(Issue(ERROR, "bad-bounds", name, f"need finite low < high, got [{lo}, {hi}]"))
            continue
        if log and lo <= 0:
            issues.append(Issue(ERROR, "log-nonpositive", name, f"log-scaled but low = {lo} <= 0"))
        if name not in used:
            issues.append(Issue(WARNING, "unused", name, "constrained but never referenced by the equations, "
                                                         "threshold, reset or refractory; it only adds a "
                                                         "nuisance dimension"))
        elif (u is not None and explicit_method and u.dim == second.dim and name in dyn):
            lo_ms = float(lo * u / second) * 1000.0
            if lo_ms < 2 * sim_dt_ms:
                issues.append(Issue(WARNING, "euler-stiff", name,
                                    f"lower bound {lo_ms:g} ms is below 2*dt = {2 * sim_dt_ms:g} ms; "
                                    f"explicit '{md.get('method')}' integration will be unstable there"))

    for name, v in fixed_items.items():
        if name in free_names:
            issues.append(Issue(ERROR, "bad-bounds", name, "is both constrained and fixed"))
            continue
        unit = v[1] if len(v) > 1 else "1"
        check_name_and_unit(name, unit)

    exprs = _model_expressions(md, eqs)
    covered = free_names | set(fixed_items)
    for name in sorted(params - covered):
        if name not in used:
            continue  # neither constrained nor referenced: harmless
        bad = _zero_div_expression(name, exprs)
        if bad is not None:
            issues.append(Issue(ERROR, "unconstrained-zero-div", name,
                                f"unconstrained, so it defaults to 0, which divides by zero in: {bad.strip()}"))
        else:
            issues.append(Issue(WARNING, "unconstrained", name,
                                "unconstrained, so it stays at Brian2's default of 0"))

    issues.sort(key=lambda i: (i.level != ERROR, i.code, i.param or ""))
    return issues


def format_issues(issues):
    if not issues:
        return "No issues found."
    return "\n".join(str(i) for i in issues)


def raise_for_issues(issues, log_warnings=True):
    """Raise ``ValueError`` if any issue is an error; log the warnings."""
    errors = [i for i in issues if i.is_error]
    if log_warnings:
        for i in issues:
            if not i.is_error:
                logger.warning(str(i))
    if errors:
        raise ValueError("Constraint validation failed:\n" + format_issues(errors))
    return issues


def validate_param_space(model, param_space, sim_dt_ms=0.1):
    """Convenience wrapper: ``validate_constraints(model, param_space=...)``."""
    if not isinstance(param_space, ParamSpace):
        raise TypeError("param_space must be a ParamSpace")
    return validate_constraints(model, param_space=param_space, sim_dt_ms=sim_dt_ms)
