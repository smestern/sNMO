"""Posterior diagnostics: held-out pairplot and simulation-based calibration (SBC).

All plots are drawn in theta space (log10 axes for log-scaled parameters),
where the prior is a box.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch

__all__ = ["pairplot_holdout", "run_sbc", "check_sbc", "sbc_rank_plot", "run_diagnostics", "theta_labels"]

logger = logging.getLogger(__name__)


def theta_labels(param_space):
    return [f"log10 {s.name} [{s.unit}]" if s.log else f"{s.name} [{s.unit}]" for s in param_space.specs]


def pairplot_holdout(bundle, theta_phys, x, index=0, n_samples=2000, path=None):
    """Pairplot of posterior samples for held-out sim ``index``, with the true theta marked."""
    import matplotlib.pyplot as plt
    from sbi.analysis import pairplot

    ps = bundle.param_space
    samples = bundle.sample(x[index], n=n_samples, physical=False)
    true_t = torch.as_tensor(ps.to_theta(theta_phys[index]), dtype=torch.float32).reshape(1, -1)
    limits = [[lo, hi] for lo, hi in zip(ps.theta_low, ps.theta_high)]
    fig, _ = pairplot(samples, points=true_t, limits=limits, labels=theta_labels(ps), figsize=(2 * ps.dim, 2 * ps.dim))
    fig.suptitle(f"{bundle.meta.get('tag', 'posterior')}: held-out simulation {index} (true value marked)")
    if path is not None:
        fig.savefig(path, dpi=100, bbox_inches="tight")
        plt.close(fig)
    return fig


def run_sbc(bundle, theta_phys, x, num_posterior_samples=500, num_workers=1):
    """SBC ranks for held-out sims. Returns ``(ranks, dap_samples)`` (torch)."""
    from sbi.diagnostics import run_sbc as _run_sbc

    th = torch.as_tensor(bundle.param_space.to_theta(theta_phys), dtype=torch.float32)
    xs = torch.as_tensor(np.asarray(x, dtype=np.float32))
    return _run_sbc(th, xs, bundle.posterior, num_posterior_samples=int(num_posterior_samples),
                    num_workers=int(num_workers), show_progress_bar=False)


def check_sbc(bundle, theta_phys, ranks, dap_samples, num_posterior_samples=500):
    """KS p-values and C2ST scores per parameter, as plain lists."""
    from sbi.diagnostics import check_sbc as _check_sbc

    th = torch.as_tensor(bundle.param_space.to_theta(theta_phys), dtype=torch.float32)
    stats = _check_sbc(ranks, th, dap_samples, num_posterior_samples=int(num_posterior_samples))
    return {k: [float(v) for v in torch.as_tensor(val).reshape(-1)] for k, val in stats.items()}


def sbc_rank_plot(bundle, ranks, num_posterior_samples=500, path=None):
    import matplotlib.pyplot as plt
    from sbi.analysis import sbc_rank_plot as _plot

    fig, _ = _plot(ranks, num_posterior_samples=int(num_posterior_samples),
                   parameter_labels=theta_labels(bundle.param_space), plot_type="hist",
                   num_bins=max(5, min(20, len(ranks) // 10)))
    if path is not None:
        fig.savefig(path, dpi=100, bbox_inches="tight")
        plt.close(fig)
    return fig


def run_diagnostics(bundle, theta_phys, x, out_dir, tag, cfg):
    """Run the configured diagnostics on held-out sims; returns a JSON-safe summary."""
    out_dir = Path(out_dir)
    summary = {"n_holdout": int(len(theta_phys))}
    if len(theta_phys) == 0:
        return summary
    if cfg.get("pairplot", True):
        try:
            p = out_dir / f"{tag}_pairplot.png"
            pairplot_holdout(bundle, theta_phys, x, 0, int(cfg.get("n_pairplot_samples", 2000)), path=p)
            summary["pairplot"] = str(p)
        except Exception as exc:  # diagnostics must never lose a trained posterior
            logger.warning("Pairplot failed: %s", exc)
            summary["pairplot_error"] = f"{type(exc).__name__}: {exc}"
    if cfg.get("sbc", True):
        n = min(int(cfg.get("n_sbc", 200)), len(theta_phys))
        k = int(cfg.get("sbc_posterior_samples", 500))
        try:
            ranks, dap = run_sbc(bundle, theta_phys[:n], x[:n], num_posterior_samples=k)
            summary["sbc"] = {"n": n, "num_posterior_samples": k,
                              **check_sbc(bundle, theta_phys[:n], ranks, dap, num_posterior_samples=k)}
            p = out_dir / f"{tag}_sbc.png"
            sbc_rank_plot(bundle, ranks, k, path=p)
            summary["sbc_plot"] = str(p)
        except Exception as exc:
            logger.warning("SBC failed: %s", exc)
            summary["sbc_error"] = f"{type(exc).__name__}: {exc}"
    return summary
