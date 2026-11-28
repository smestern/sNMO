"""Build an amortized NPE posterior for any neuron model.

Runs a wide parameter scan over the model's prior on a fixed stimulus
protocol, trains a neural posterior estimator on the resulting features, and
saves a portable bundle (``<tag>_bundle.pt``) that the SBI optimizer can reuse
as ``prefit_posterior`` and that turns any recording into a posterior over
parameters.

Python::

    from sNMO.create_posterior import build_posterior
    bundle = build_posterior(model="adEx", tag="adex_wide", overrides=["simulation.n_sims=20000"])
    x_o = bundle.observe_file("cell.nwb")
    samples = bundle.sample(x_o, n=1000)      # physical units, columns = bundle.names

Command line (``python -m sNMO.create_posterior`` or ``snmo-posterior``)::

    snmo-posterior validate --model cadEx
    snmo-posterior build --model adEx --tag adex --out posteriors --n-sims 100000 --workers 8
    snmo-posterior infer --bundle posteriors/adex_bundle.pt --file cell.nwb
    snmo-posterior print-config

Nothing runs at import time, and this module does not import ``snm_fit``
(which switches Brian2 to Cython codegen globally).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import logging
import sys
import warnings
from pathlib import Path

import numpy as np

from .sbi_tools.config import (load_config, model_label, model_to_json, resolve_constraints, resolve_model)
from .sbi_tools.params import ParamSpace
from .sbi_tools.simulator import BrianFeatureSimulator, load_sims, run_simulations
from .sbi_tools.stimulus import protocol_from_config
from .sbi_tools.validate import format_issues, raise_for_issues, validate_constraints

__all__ = ["build_posterior", "prepare", "dry_run", "generate_posterior", "main"]

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------
# Python API
# ----------------------------------------------------------------------

def prepare(config=None, *, tag=None, model=None, overrides=None, output_dir=None):
    """Resolve the config into ``(cfg, model_spec, param_space, protocol, simulator, issues)``.

    Does not simulate or validate-raise; :func:`build_posterior` and the
    ``validate`` command build on it.
    """
    cfg = load_config(config, overrides)
    if tag is not None:
        cfg["tag"] = tag
    if model is not None:
        cfg["model"] = model
    if output_dir is not None:
        cfg["output_dir"] = str(output_dir)
    model_spec = resolve_model(cfg["model"])
    block = resolve_constraints(cfg["prior"], cfg["model"])
    pr = cfg["prior"]
    ps = ParamSpace.from_constraints(block, log_scale=pr.get("log_scale", "auto"), fixed=pr.get("fixed") or {},
                                     log_ratio_threshold=pr.get("log_ratio_threshold"))
    protocol = protocol_from_config(cfg["stimulus"])
    sm = cfg["simulation"]
    # integration dt: explicit sim_dt, else Brian2's 0.1 ms default (or the protocol dt if finer)
    eff_dt = float(sm.get("sim_dt") or min(protocol.dt, 0.1))
    issues = validate_constraints(model_spec, param_space=ps, sim_dt_ms=eff_dt)
    fe = cfg["features"]
    sim = BrianFeatureSimulator(model_spec, ps, protocol, features=fe["name"], feature_kwargs=fe.get("kwargs") or {},
                                feature_module=fe.get("module"), codegen_target=sm.get("codegen_target", "auto"),
                                sim_dt=sm.get("sim_dt"), record_dt=sm.get("record_dt"),
                                max_abs_feature=sm.get("max_abs_feature", 1e4))
    return cfg, model_spec, ps, protocol, sim, issues


def dry_run(sim, n=16, seed=0):
    """Simulate ``n`` prior draws; returns ``(theta_phys, x, summary)``."""
    theta = sim.param_space.sample_physical(n, rng=seed)
    x = sim.simulate(theta)
    valid = np.all(np.isfinite(x), axis=1)
    summary = {"n": int(n), "invalid_fraction": float(1 - valid.mean()), "features": []}
    for j, name in enumerate(sim.feature_names or range(x.shape[1])):
        col = x[valid, j]
        summary["features"].append({"name": str(name), "min": float(col.min()) if len(col) else None,
                                    "max": float(col.max()) if len(col) else None})
    return theta, x, summary


def _filter_in_prior(ps, theta_phys, x, source):
    inside = ps.in_bounds(theta_phys)
    if not inside.all():
        n_out = int((~inside).sum())
        warnings.warn(f"{n_out}/{len(inside)} simulations from {source} lie outside the prior bounds and are dropped",
                      stacklevel=3)
    return theta_phys[inside], x[inside]


def build_posterior(config=None, *, tag=None, model=None, from_sims=None, no_train=False, overrides=None,
                    show=False, output_dir=None):
    """Simulate (or load simulations), train an NPE posterior, run diagnostics, save the bundle.

    Parameters
    ----------
    config : dict or path, optional
        Merged onto the packaged ``posterior_config.json``; unknown keys raise.
    tag, model, output_dir : optional
        Shortcuts for the ``tag`` / ``model`` / ``output_dir`` config keys.
    from_sims : str or (theta.npy, x.npy), optional
        Train on existing simulations instead of simulating
        (see :func:`~sNMO.sbi_tools.simulator.load_sims`).
    no_train : bool
        Only simulate; returns a dict with ``theta``, ``x`` and ``sims_dir``.
    overrides : list of str
        ``"section.key=value"`` overrides (values parsed as JSON).
    show : bool
        Show the diagnostic figures at the end.

    Returns
    -------
    PosteriorBundle (or a dict when ``no_train``)
    """
    cfg, model_spec, ps, protocol, sim, issues = prepare(config, tag=tag, model=model, overrides=overrides,
                                                         output_dir=output_dir)
    raise_for_issues(issues)
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    tag = cfg["tag"]
    sm = cfg["simulation"]

    if from_sims is not None:
        theta_phys, x, sim_info = load_sims(from_sims)
        if theta_phys.shape[1] != ps.dim:
            raise ValueError(f"Simulations have {theta_phys.shape[1]} parameters, the prior has {ps.dim} {ps.names}")
        if sim.n_features is not None and x.shape[1] != sim.n_features:
            raise ValueError(f"Simulations have {x.shape[1]} features but feature set {sim.features!r} on this "
                             f"protocol gives {sim.n_features}; for legacy *_res_ds.npy use features.name=legacy")
        theta_phys, x = _filter_in_prior(ps, theta_phys, x, from_sims)
        sims_dir = sim_info.get("source")
    else:
        sims_dir = out / "sims"
        theta_phys, x = run_simulations(sim, sm["n_sims"], sims_dir, chunk_size=sm["chunk_size"],
                                        n_workers=sm["n_workers"], seed=sm["seed"], resume=sm.get("resume", True))
        sim_info = {"source": str(sims_dir)}

    valid = np.all(np.isfinite(x), axis=1) & np.all(np.isfinite(theta_phys), axis=1)
    sim_stats = {"n_sims": int(len(x)), "n_invalid": int((~valid).sum()),
                 "invalid_fraction": float(1 - valid.mean()) if len(x) else 1.0,
                 "source": json.loads(json.dumps(sim_info.get("source"), default=str)), "seed": sm["seed"]}
    if sim_stats["invalid_fraction"] > 0.5:
        warnings.warn(f"{sim_stats['invalid_fraction']:.0%} of simulations are invalid; consider narrowing the prior",
                      stacklevel=2)
    if no_train:
        return {"theta": theta_phys, "x": x, "sims_dir": str(sims_dir), "simulation": sim_stats}

    from .sbi_tools.diagnostics import run_diagnostics
    from .sbi_tools.posterior import (PosteriorBundle, estimator_kwargs_from_config, export_legacy_pickles,
                                      save_bundle, train_npe, versions, _x_stats)

    tr = cfg["training"]
    idx = np.flatnonzero(valid)
    rng = np.random.default_rng(int(sm["seed"]) + 1)
    rng.shuffle(idx)
    n_hold = min(int(cfg["diagnostics"].get("n_holdout", 0)), len(idx) // 5)
    hold, train = idx[:n_hold], idx[n_hold:]
    theta_t = ps.to_theta(theta_phys)
    est_kw = estimator_kwargs_from_config(tr)
    device = tr.get("device", "cpu")
    print(f"[train] {len(train)} sims ({sim_stats['n_invalid']} invalid dropped, {n_hold} held out); "
          f"{est_kw['model']} on {ps.dim} params x {x.shape[1]} features", flush=True)
    posterior, estimator, train_info = train_npe(
        theta_t[train], x[train], ps.prior(device), estimator_kwargs=est_kw,
        training_batch_size=tr["training_batch_size"], learning_rate=tr["learning_rate"],
        validation_fraction=tr["validation_fraction"], stop_after_epochs=tr["stop_after_epochs"],
        max_num_epochs=tr["max_num_epochs"], device=device, seed=sm["seed"])
    print(f"[train] {train_info['epochs_trained']} epochs, best validation loss "
          f"{train_info['best_validation_loss']:.4f}", flush=True)

    n_keep = min(1000, len(train))
    meta = {"tag": tag, "created": _dt.datetime.now().isoformat(timespec="seconds"),
            "model": model_to_json(model_spec), "model_label": model_label(cfg["model"]),
            "features": {"name": sim.features, "module": sim.feature_module, "kwargs": sim.feature_kwargs,
                         "names": sim.feature_names},
            "estimator_kwargs": est_kw, "training": train_info, "simulation": sim_stats,
            "simulator": {"codegen_target": sim.codegen_target, "sim_dt": sim.sim_dt, "record_dt": sim.record_dt,
                          "max_abs_feature": sim.max_abs_feature},
            "x_stats": _x_stats(x[train]), "validation_issues": [str(i) for i in issues], "config": cfg,
            "versions": versions()}
    bundle = PosteriorBundle(posterior, ps, protocol, meta=meta, estimator=estimator,
                             theta_sample=theta_t[train][:n_keep], x_sample=x[train][:n_keep])
    path = out / f"{tag}_bundle.pt"
    save_bundle(bundle, path)              # save before diagnostics, which can be slow
    print(f"[save] {path}", flush=True)
    bundle.meta["diagnostics"] = run_diagnostics(bundle, theta_phys[hold], x[hold], out, tag, cfg["diagnostics"])
    bundle.meta["paths"] = {"bundle": str(path), "json": str(path.with_suffix(".json"))}
    if cfg.get("legacy_pickles"):
        bundle.meta["paths"]["legacy_pickles"] = export_legacy_pickles(bundle, out / tag)
    save_bundle(bundle, path)
    if show:
        import matplotlib.pyplot as plt
        from .sbi_tools.diagnostics import pairplot_holdout
        if n_hold:
            pairplot_holdout(bundle, theta_phys[hold], x[hold], 0, cfg["diagnostics"].get("n_pairplot_samples", 2000))
        plt.show()
    return bundle


def generate_posterior(tag="", load_prev=True, config=None):
    """Deprecated: use :func:`build_posterior`. ``load_prev`` maps to ``from_sims=tag``."""
    warnings.warn("generate_posterior() is deprecated; use sNMO.create_posterior.build_posterior()",
                  DeprecationWarning, stacklevel=2)
    return build_posterior(config, tag=tag or None, from_sims=(tag if load_prev and tag else None))


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------

def _quiet_brian2():
    """CLI only: hide Brian2's 'object never included in a network' notes from model introspection."""
    from brian2 import BrianLogger
    BrianLogger.suppress_name("unused_brian_object")


def _common(p):
    p.add_argument("--config", help="JSON config merged onto the packaged posterior_config.json")
    p.add_argument("--model", help="built-in name, 'pkg.mod:ATTR', or inline JSON dict")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                   help="config override, e.g. --set training.max_num_epochs=50 (repeatable)")


def _overrides_from_args(a):
    ov = list(a.overrides or [])
    for flag, key in (("out", "output_dir"), ("n_sims", "simulation.n_sims"), ("chunk_size", "simulation.chunk_size"),
                      ("workers", "simulation.n_workers")):
        v = getattr(a, flag, None)
        if v is not None:
            ov.append(f"{key}={json.dumps(v)}")
    if getattr(a, "legacy_pickles", False):
        ov.append("legacy_pickles=true")
    return ov


def _model_arg(a):
    if a.model and a.model.strip().startswith("{"):
        return json.loads(a.model)
    return a.model


def _fmt(v):
    return f"{v:.4g}"


def _cmd_build(a):
    res = build_posterior(a.config, tag=a.tag, model=_model_arg(a), from_sims=a.from_sims, no_train=a.no_train,
                          overrides=_overrides_from_args(a), show=a.show)
    if a.no_train:
        print(f"Simulations in {res['sims_dir']}: {res['simulation']}")
    else:
        d = res.meta.get("diagnostics", {})
        if "sbc" in d:
            print("[sbc] KS p-values: " + ", ".join(f"{n}={p:.3g}" for n, p in zip(res.names, d["sbc"]["ks_pvals"])))
        print(f"Done: {res.meta['paths']['bundle']}")
    return 0


def _cmd_validate(a):
    cfg, model_spec, ps, protocol, sim, issues = prepare(a.config, model=_model_arg(a), overrides=a.overrides)
    print(f"Model: {model_label(cfg['model'])}  |  {ps}")
    print(f"Protocol: {protocol.n_sweeps} sweeps {protocol.amplitudes.tolist()}, {protocol.duration:g} s at "
          f"{protocol.dt:g} ms, subthreshold {protocol.subthreshold}")
    print(format_issues(issues))
    if any(i.is_error for i in issues):
        return 1
    if a.n_dry > 0:
        _, x, summ = dry_run(sim, a.n_dry, seed=cfg["simulation"]["seed"])
        print(f"Dry run: {a.n_dry} draws, invalid fraction {summ['invalid_fraction']:.0%}")
        w = max(len(f["name"]) for f in summ["features"])
        for f in summ["features"]:
            rng = "all invalid" if f["min"] is None else f"[{_fmt(f['min'])}, {_fmt(f['max'])}]"
            print(f"  {f['name']:<{w}}  {rng}")
    return 0


def _cmd_infer(a):
    from .sbi_tools.posterior import load_posterior_any
    b = load_posterior_any(a.bundle)
    x = b.observe_file(a.file, stim_names_inc=a.stim_inc, stim_names_exc=a.stim_exc)
    print(f"{b}\nObservation:")
    for n, v in zip(b.feature_names or range(len(x)), x):
        print(f"  {n}: {_fmt(v)}")
    samples = b.sample(x, n=a.n_samples)
    m = b.map(x)
    lo, med, hi = np.percentile(samples, [5, 50, 95], axis=0)
    print(f"\n{'param':<10}{'MAP':>12}{'median':>12}{'5%':>12}{'95%':>12}  unit")
    for j, s in enumerate(b.param_space.specs):
        print(f"{s.name:<10}{_fmt(m[j]):>12}{_fmt(med[j]):>12}{_fmt(lo[j]):>12}{_fmt(hi[j]):>12}  {s.unit}")
    if a.save_samples:
        np.savetxt(a.save_samples, samples, delimiter=",", header=",".join(b.names), comments="")
        print(f"Samples written to {a.save_samples}")
    return 0


def _cmd_print_config(a):
    cfg = load_config(a.config, a.overrides)
    if a.model:
        cfg["model"] = _model_arg(a)
    print(json.dumps(cfg, indent=2))
    return 0


def make_parser():
    ap = argparse.ArgumentParser(prog="snmo-posterior", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="simulate, train and save a posterior bundle")
    _common(b)
    b.add_argument("--tag")
    b.add_argument("--out", help="output directory (config output_dir)")
    b.add_argument("--n-sims", type=int)
    b.add_argument("--chunk-size", type=int)
    b.add_argument("--workers", type=int)
    b.add_argument("--from-sims", help="sims dir, 'theta.npy,x.npy', or legacy TAG prefix")
    b.add_argument("--no-train", action="store_true", help="only run the simulations")
    b.add_argument("--legacy-pickles", action="store_true", help="also write TAG_post/_dens_est/_prior.pkl")
    b.add_argument("--show", action="store_true", help="show figures (default: Agg backend, files only)")
    b.set_defaults(func=_cmd_build)

    v = sub.add_parser("validate", help="check constraints and run a short dry run")
    _common(v)
    v.add_argument("--n-dry", type=int, default=16, help="prior draws to simulate (0 to skip)")
    v.set_defaults(func=_cmd_validate)

    i = sub.add_parser("infer", help="posterior for a recording")
    i.add_argument("--bundle", required=True)
    i.add_argument("--file", required=True, help="NWB or ABF recording")
    i.add_argument("--n-samples", type=int, default=1000)
    i.add_argument("--stim-inc", nargs="*")
    i.add_argument("--stim-exc", nargs="*")
    i.add_argument("--save-samples", help="CSV path for posterior samples")
    i.set_defaults(func=_cmd_infer)

    pc = sub.add_parser("print-config", help="print the resolved config")
    _common(pc)
    pc.set_defaults(func=_cmd_print_config)
    return ap


def main(argv=None):
    a = make_parser().parse_args(argv)
    if not getattr(a, "show", False):
        import matplotlib
        matplotlib.use("Agg", force=True)
    _quiet_brian2()
    try:
        return a.func(a)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        msg = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
        print(f"error: {msg}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
