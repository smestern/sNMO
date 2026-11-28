"""End-to-end: simulate, train, save/load a tiny posterior bundle and use it from SBI_optimizer.

Uses the custom LIF from test_custom_model.py (3 params, 2 sweeps of 0.3 s,
200 sims, 5 epochs). Marked slow; needs sbi + torch.
"""
import json
import warnings

import numpy as np
import pytest

pytest.importorskip("sbi")
torch = pytest.importorskip("torch")

from sNMO.create_posterior import build_posterior  # noqa: E402
from sNMO.sbi_tools import simulator as simmod  # noqa: E402
from sNMO.sbi_tools.posterior import load_bundle, load_posterior_any  # noqa: E402

pytestmark = pytest.mark.slow

LIF = {
    "eqs": """
        dv/dt = (EL - v + R * in_current(t)) / tau : volt (unless refractory)
        EL : volt
        R : ohm
        tau : second
    """,
    "threshold": "v > -50*mV", "reset": "v = EL", "refractory": "2*ms", "method": "euler",
    "input_var": "in_current", "input_unit": "nA", "output_var": "v", "output_unit": "mV",
    "init_var": {"v": "EL"},
}
LIF_CONSTRAINTS = {"EL": [-80, -60], "R": [50, 500], "tau": [5, 50], "units": ["mV", "Mohm", "ms"]}


def tiny_config(out, **extra):
    cfg = {
        "tag": "tiny", "output_dir": str(out), "model": LIF,
        "prior": {"constraints": LIF_CONSTRAINTS, "log_scale": ["R", "tau"]},
        "stimulus": {"amplitudes": [-0.1, 0.3], "onset": 0.1, "offset": 0.25, "duration": 0.3, "dt": 0.1},
        "simulation": {"n_sims": 200, "chunk_size": 100, "codegen_target": "numpy", "seed": 3},
        "training": {"max_num_epochs": 5, "training_batch_size": 50, "hidden_features": 20, "num_transforms": 2},
        "diagnostics": {"n_holdout": 20, "n_pairplot_samples": 200, "n_sbc": 10, "sbc_posterior_samples": 50},
    }
    for k, v in extra.items():
        cfg[k] = {**cfg.get(k, {}), **v} if isinstance(v, dict) and isinstance(cfg.get(k), dict) else v
    return cfg


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    out = tmp_path_factory.mktemp("tiny_posterior")
    cfg = tiny_config(out)
    bundle = build_posterior(cfg)
    return out, cfg, bundle


def test_files_and_samples(tiny):
    out, _, b = tiny
    for name in ("tiny_bundle.pt", "tiny_bundle.json", "tiny_pairplot.png", "tiny_sbc.png", "sims/manifest.json",
                 "sims/theta.npy", "sims/x.npy", "sims/chunk_00000.npz", "sims/chunk_00001.npz"):
        assert (out / name).exists(), name
    meta = json.loads((out / "tiny_bundle.json").read_text())
    assert meta["features"]["names"] == ["rate[-0.1]", "rate[0.3]", "isi[-0.1]", "isi[0.3]", "rmp",
                                         "vsteady[-0.1]", "vmin[-0.1]"]
    assert meta["param_space"]["params"][1]["log"] is True
    assert meta["simulation"]["n_sims"] == 200
    assert "sbc" in meta["diagnostics"], meta["diagnostics"]
    assert set(meta["versions"]) >= {"sNMO", "sbi", "torch", "brian2"}
    x = np.load(out / "sims" / "x.npy")
    x_o = x[np.all(np.isfinite(x), axis=1)][0]
    s = b.sample(x_o, n=100)
    assert s.shape == (100, 3)
    assert np.all(b.param_space.in_bounds(s))
    assert b.map(x_o, num_iter=20, num_init_samples=50).shape == (3,)


def test_resume_skips_simulation(tiny, monkeypatch):
    out, cfg, _ = tiny
    before = np.load(out / "sims" / "x.npy")

    def boom(self, theta):
        raise AssertionError("simulate() must not be called on resume")

    monkeypatch.setattr(simmod.BrianFeatureSimulator, "simulate", boom)
    res = build_posterior(cfg, no_train=True)
    np.testing.assert_array_equal(res["x"], before)
    with pytest.raises(ValueError, match="Refusing to resume"):
        build_posterior(tiny_config(out, simulation={"seed": 99}), no_train=True)


def test_load_bundle_round_trip(tiny):
    out, _, b = tiny
    b2 = load_bundle(out / "tiny_bundle.pt")
    assert b2.names == b.names and b2.feature_names == b.feature_names
    np.testing.assert_array_equal(b2.protocol.currents, b.protocol.currents)
    theta = np.load(out / "sims" / "theta.npy")[:8]
    x = np.load(out / "sims" / "x.npy")
    ok = np.flatnonzero(np.all(np.isfinite(x), axis=1))[:8]
    x_o = x[ok[0]]
    np.testing.assert_allclose(b2.log_prob(theta, x_o), b.log_prob(theta, x_o), atol=1e-5)
    # the rebuilt simulator reproduces the training data
    sim = b2.simulator(codegen_target="numpy")
    np.testing.assert_allclose(sim.simulate(np.load(out / "sims" / "theta.npy")[ok]), x[ok], rtol=1e-5, atol=1e-5)
    assert load_posterior_any(out).names == b.names        # directory form


def test_check_x(tiny):
    out, _, b = tiny
    x = np.load(out / "sims" / "x.npy")
    x_o = x[np.all(np.isfinite(x), axis=1)][0]
    with pytest.raises(ValueError, match="expects 7"):
        b.check_x(x_o[:-1])
    with pytest.raises(ValueError, match="non-finite"):
        b.check_x(np.full(7, np.nan))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert b.check_x(x_o) == []
    with pytest.warns(UserWarning, match="outside the training distribution"):
        ood = b.check_x(x_o + 1000.0)
    assert "rmp" in ood


def test_observation_matches_simulator(tiny):
    """compute_observation on a sim trace with 0.2 s of padding gives the simulator's row."""
    from brian2 import mV, second
    from sNMO.sbi_tools.features import compute_observation
    out, _, b = tiny
    sim = b.simulator(codegen_target="numpy")
    theta = np.load(out / "sims" / "theta.npy")[:1]
    x_sim = sim.simulate(theta)[0]
    m = sim._get_model()
    p = b.protocol
    pad = int(round(0.2 * 1000 / p.dt))
    t = np.arange(p.n_samples + pad) * p.dt / 1000
    Y, C, spikes = [], [], []
    for s in range(p.n_sweeps):
        M, V = m.run_sim(sweepNumber=s)
        v = np.asarray(V.v[0] / mV)
        Y.append(np.concatenate([np.full(pad, v[0]), v]))
        C.append(np.concatenate([np.zeros(pad), p.currents[s]]))
        spikes.append(np.asarray(M.t[:] / second) + 0.2)
    X = np.tile(t, (p.n_sweeps, 1))
    x_obs = compute_observation(b.feature_set, p, X, np.vstack(Y), np.vstack(C), spike_times=spikes)
    np.testing.assert_allclose(x_obs, x_sim, rtol=1e-5, atol=1e-4)


def test_legacy_pickles_round_trip(tiny, tmp_path):
    out, cfg, _ = tiny
    lcfg = tiny_config(tmp_path, tag="legacy", prior={"log_scale": []}, legacy_pickles=True,
                       diagnostics={"pairplot": False, "sbc": False})
    b = build_posterior(lcfg, from_sims=str(out / "sims"))
    for suffix in ("_post.pkl", "_dens_est.pkl", "_prior.pkl"):
        assert (tmp_path / f"legacy{suffix}").exists()
    lb = load_posterior_any(tmp_path / "legacy_post.pkl")
    assert lb.names == b.names
    assert "legacy_pickle" in lb.meta
    x = np.load(out / "sims" / "x.npy")
    x_o = x[np.all(np.isfinite(x), axis=1)][0]
    theta = np.load(out / "sims" / "theta.npy")[:4]
    np.testing.assert_allclose(lb.log_prob(theta, x_o), b.log_prob(theta, x_o), atol=1e-5)
    # log-scaled spaces cannot be exported
    with pytest.raises(ValueError, match="log-scaled"):
        build_posterior(tiny_config(tmp_path / "x", tag="bad", legacy_pickles=True,
                                    diagnostics={"pairplot": False, "sbc": False}), from_sims=str(out / "sims"))


# ---------------------------------------------------------------- SBI_optimizer consumer

def _x_obs(out):
    x = np.load(out / "sims" / "x.npy")
    return x[np.all(np.isfinite(x), axis=1)][0]


def test_sbi_optimizer_with_prefit_bundle(tiny):
    from brian2 import Quantity, mV, ms, ohm
    from sNMO.optimizer.optimizer import SBI_optimizer
    out, _, b = tiny
    opt = SBI_optimizer(dict(LIF_CONSTRAINTS), batch_size=40, rounds=1, x_obs=_x_obs(out),
                        prefit_posterior=str(out / "tiny_bundle.pt"), log_scale=["R", "tau"],
                        thresholder_samples=20_000, training_kwargs={"max_num_epochs": 5}, plot=False)
    assert opt.prefit and opt.param_space == b.param_space
    assert opt.warm_start_rows == len(b.theta_sample) > 0
    q = opt.ask()
    assert set(q) == {"EL", "R", "tau"}
    assert q["EL"].dim == mV.dim and q["R"].dim == ohm.dim and q["tau"].dim == ms.dim
    assert q["EL"].shape == (40,)
    assert np.all(b.param_space.in_bounds(opt.param_list))
    x = b.simulator(codegen_target="numpy").simulate(opt.param_list)
    opt.tell(q, x)
    assert len(opt.posteriors) == 2 and opt.posts is opt.posteriors
    res = opt.get_result(use_map=False, points=100)
    assert set(res) == {"EL", "R", "tau"}
    assert all(isinstance(v, Quantity) for v in res.values())
    assert res["R"].dim == ohm.dim
    res_map = opt.get_result(map_kwargs={"num_iter": 10, "num_init_samples": 50, "num_to_optimize": 5})
    assert res_map["tau"].dim == ms.dim
    assert opt.sample_posterior(20).shape == (20, 3)


def test_sbi_optimizer_amortized_only_and_errors(tiny):
    from sNMO.optimizer.optimizer import SBI_optimizer, snmOptimizer
    out, _, b = tiny
    opt = snmOptimizer(dict(LIF_CONSTRAINTS), 10, 0, backend="sbi",
                       sbi_kwargs=dict(x_obs=_x_obs(out), prefit_posterior=b, thresholder_samples=20_000))
    res = opt.get_result(use_map=False, points=50)        # no rounds: the amortized posterior answers
    assert set(res) == set(b.names)
    renamed = {"EL": [-80, -60], "Rm": [50, 500], "tau": [5, 50], "units": ["mV", "Mohm", "ms"]}
    with pytest.raises(ValueError, match="do not match"):
        SBI_optimizer(renamed, 10, 1, prefit_posterior=b)
    with pytest.warns(UserWarning, match="differs from the constraints"):
        SBI_optimizer({**LIF_CONSTRAINTS, "EL": [-90, -60]}, 10, 1, prefit_posterior=b, log_scale=["R", "tau"])
    with pytest.raises(NotImplementedError):
        SBI_optimizer(dict(LIF_CONSTRAINTS), 10, 1, sample_conditional={"EL": -70})
    fresh = SBI_optimizer(dict(LIF_CONSTRAINTS), 10, 1)
    with pytest.raises(ValueError, match="No observation"):
        fresh.get_result()
    assert fresh.ask(5)["EL"].shape == (5,)              # prior proposal
