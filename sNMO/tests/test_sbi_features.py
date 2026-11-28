"""Feature sets, the registry, and observations from recordings (no sbi needed)."""
import textwrap

import numpy as np
import pytest

from sNMO.sbi_tools import features as F
from sNMO.sbi_tools.features import SweepBatch, compute_observation, get_feature_set, register_feature_set
from sNMO.sbi_tools.stimulus import step_protocol

SPIKING = dict(C=[90, 120], taum=[20, 30], EL=[-70, -65], VT=[-50, -52], tauw=[100, 150], a=[2, 1], b=[50, 30],
               VR=[-60, -58], DeltaT=[2, 2], refrac=[2, 2])
UNITS = dict(C="pF", taum="ms", EL="mV", VT="mV", tauw="ms", a="nS", b="pA", VR="mV", DeltaT="mV", refrac="ms")


def _quantities(params):
    from sNMO.sbi_tools.params import resolve_unit
    return {k: np.asarray(v, dtype=float) * resolve_unit(UNITS[k]) for k, v in params.items()}


def _simulate_batches(protocol, params, model_name="adEx"):
    """Run a brian2_model on a protocol and wrap each sweep as a SweepBatch."""
    from sNMO.b2_model.brian2_model import brian2_model
    m = protocol.attach_to_model(brian2_model(model_name))
    q = _quantities(params)
    m.set_params(q)
    m.N = len(next(iter(params.values())))
    batches = []
    for s in range(protocol.n_sweeps):
        M, V = m.run_sim(sweepNumber=s)
        batches.append(SweepBatch.from_monitors(M, V, protocol.currents[s]))
    return m, q, batches


@pytest.fixture(scope="module")
def tiny_run():
    p = step_protocol([-50, 50, 100], onset=0.1, offset=0.5, duration=0.6, dt=0.1)
    m, q, batches = _simulate_batches(p, SPIKING)
    return p, m, q, batches


# ---------------------------------------------------------------- hand-built

def _handbuilt():
    p = step_protocol([50, -50], onset=0.3, offset=1.3, duration=1.5, dt=0.1)
    t = p.t
    v0 = np.full((2, len(t)), -65.0)
    v0[1] = -60.0
    s0 = SweepBatch(t=t, v=v0, i=p.currents[0], spike_i=[0, 0, 0, 0, 0], spike_t=[0.1, 0.5, 0.6, 0.7, 1.4])
    v1 = np.full((2, len(t)), -70.0)
    step = (t >= 0.3 - 1e-9) & (t < 1.3 - 1e-9)
    v1[0, step] = -80.0
    v1[0, (t >= 0.35) & (t < 0.355)] = -90.0
    v1[1] = -60.0
    v1[1, step] = -75.0
    s1 = SweepBatch(t=t, v=v1, i=p.currents[1], spike_i=[], spike_t=[])
    return p, [s0, s1]


def test_standard_handbuilt_exact():
    p, batches = _handbuilt()
    fs = get_feature_set("standard")
    names = fs.feature_names(p)
    assert names == ["rate[50]", "rate[-50]", "isi[50]", "isi[-50]", "rmp", "vsteady[-50]", "vmin[-50]"]
    x = fs.compute(batches, p)
    assert x.shape == (2, 7)
    row = dict(zip(names, x[0]))
    assert row["rate[50]"] == pytest.approx(3.0)          # spikes at 0.1 and 1.4 s are outside the step
    assert row["isi[50]"] == pytest.approx(100.0)
    assert row["rate[-50]"] == 0 and row["isi[-50]"] == 0
    assert row["rmp"] == pytest.approx(-67.5)
    assert row["vsteady[-50]"] == pytest.approx(-80.0)
    assert row["vmin[-50]"] == pytest.approx(-90.0)       # 5 ms dip survives 1 ms smoothing
    other = dict(zip(names, x[1]))
    assert other["rate[50]"] == 0 and other["isi[50]"] == 0
    assert other["rmp"] == pytest.approx(-60.0)
    assert other["vsteady[-50]"] == pytest.approx(-75.0) and other["vmin[-50]"] == pytest.approx(-75.0)
    # heavy smoothing pulls the dip up
    assert fs.compute(batches, p, smooth_ms=20)[0, 6] > -90


def test_select_and_spike_trains():
    p, batches = _handbuilt()
    sub = batches[0].select([1, 0])
    assert sub.n == 2
    np.testing.assert_array_equal(sub.spike_trains()[1], [0.1, 0.5, 0.6, 0.7, 1.4])
    assert len(sub.spike_trains()[0]) == 0


# ---------------------------------------------------------------- registry

def test_registry_operations():
    assert {"standard", "legacy"} <= set(F.list_feature_sets())
    name = "_test_tmp_set"
    try:
        @register_feature_set(name, names=["mean_v"], description="mean V of sweep 0")
        def _mean_v(batches, protocol):
            return batches[0].v.mean(axis=1, keepdims=True)

        p, batches = _handbuilt()
        fs = get_feature_set(name)
        assert fs.description == "mean V of sweep 0"
        assert fs.compute(batches, p).shape == (2, 1)
        with pytest.raises(ValueError, match="already registered"):
            register_feature_set(name, _mean_v)
        register_feature_set(name, lambda b, pr: np.zeros((b[0].n, 2)), names=["a", "b"], overwrite=True)
        assert get_feature_set(name).compute(batches, p).shape == (2, 2)
        register_feature_set(name, lambda b, pr: np.zeros((b[0].n, 3)), names=["a"], overwrite=True)
        with pytest.raises(ValueError, match="declares 1 names"):
            get_feature_set(name).compute(batches, p)
    finally:
        F.unregister_feature_set(name)
    with pytest.raises(KeyError, match="Unknown feature set"):
        get_feature_set(name)


def test_plugin_module(tmp_path, monkeypatch):
    mod = tmp_path / "snmo_test_plugin_feats.py"
    mod.write_text(textwrap.dedent("""
        import numpy as np
        from sNMO.sbi_tools.features import register_feature_set

        @register_feature_set("plugin_count", names=lambda protocol, **kw: [f"n[{i}]" for i in range(protocol.n_sweeps)])
        def plugin_count(batches, protocol, scale=1.0):
            return scale * np.column_stack([np.bincount(b.spike_i, minlength=b.n) for b in batches])
    """))
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        fs = get_feature_set("plugin_count", module="snmo_test_plugin_feats")
        p, batches = _handbuilt()
        np.testing.assert_array_equal(fs.compute(batches, p, scale=2.0), [[10, 0], [0, 0]])
        assert fs.feature_names(p) == ["n[0]", "n[1]"]
    finally:
        F.unregister_feature_set("plugin_count")


# ---------------------------------------------------------------- simulations

def test_sim_batch_equals_recordings(tiny_run):
    p, _, _, batches = tiny_run
    fs = get_feature_set("standard")
    x = fs.compute(batches, p)
    assert x.shape == (2, len(fs.feature_names(p)))
    assert x[:, 2].sum() > 0, "the 100 pA sweep should spike"
    for k in range(2):
        rec = [SweepBatch.from_recording(b.t, b.v[k], b.i, b.spike_trains()[k]) for b in batches]
        np.testing.assert_allclose(fs.compute(rec, p)[0], x[k], rtol=0, atol=1e-12)


def test_legacy_matches_build_feature_curve(tiny_run):
    from sNMO.b2_model.objectives import build_feature_curve
    p, m, q, batches = tiny_run
    ref = build_feature_curve(m, q)
    got = get_feature_set("legacy").compute(batches, p)
    assert got.shape == ref.shape
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)


def test_observation_from_padded_trace(tiny_run):
    """A sim trace with 0.2 s of extra baseline in front aligns back onto the protocol."""
    p, _, _, batches = tiny_run
    fs = get_feature_set("standard")
    x_sim = fs.compute(batches, p)[0]
    pad = int(round(0.2 * 1000 / p.dt))
    n = p.n_samples + pad
    t = np.arange(n) * p.dt / 1000
    X = np.tile(t, (p.n_sweeps, 1))
    Y = np.vstack([np.concatenate([np.full(pad, b.v[0, 0]), b.v[0]]) for b in batches])
    C = np.vstack([np.concatenate([np.zeros(pad), b.i]) for b in batches])
    spikes = [b.spike_trains()[0] + 0.2 for b in batches]
    x_obs, al = compute_observation(fs, p, X, Y, C, spike_times=spikes, return_aligned=True)
    np.testing.assert_allclose(al.shift, 0.2, atol=1e-12)
    np.testing.assert_allclose(x_obs, x_sim, rtol=1e-9, atol=1e-9)


def test_observation_detects_spikes_with_ipfx():
    """No spike_times given: IPFX detects them per sweep (uneven sweep lengths allowed)."""
    pytest.importorskip("ipfx")
    fs_hz, onset, n = 50_000, 1.02, 125_000
    t = np.arange(n) / fs_hz
    X, Y, C = [], [], []
    for a in (50, -70, 70, -50):
        c = np.zeros(n)
        c[(t >= 0.02) & (t < 0.03)] = -100.0                       # test pulse
        c[(t >= onset) & (t < onset + 1.0)] = a
        v = -70.0 + 0.1 * c
        if a > 0:
            for s in (0.1, 0.25, 0.45):                            # 0.5 ms rise to +30 mV, 1 ms fall
                k = int((onset + s) * fs_hz)
                v[k:k + 25] = np.linspace(-50, 30, 25)
                v[k + 25:k + 75] = np.linspace(30, -60, 50)
        X.append(t)
        Y.append(v)
        C.append(c)
    p = step_protocol([-70, -50, 50, 70])
    fs = get_feature_set("standard")
    x = dict(zip(fs.feature_names(p), compute_observation(fs, p, np.vstack(X), np.vstack(Y), np.vstack(C))))
    assert x["rate[50]"] == pytest.approx(3.0) and x["rate[70]"] == pytest.approx(3.0)
    assert x["isi[50]"] == pytest.approx(175.0, abs=0.5)
    assert x["rate[-70]"] == 0 and x["vsteady[-70]"] == pytest.approx(-77.0)
    X[0], Y[0], C[0] = X[0][:-1000], Y[0][:-1000], C[0][:-1000]    # uneven sweeps (list input)
    x2 = compute_observation(fs, p, X, Y, C)
    np.testing.assert_allclose(x2, list(x.values()))
