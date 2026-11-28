"""ParamSpace and stimulus protocols / alignment (no sbi needed)."""
import numpy as np
import pytest

from sNMO.sbi_tools.params import ParamSpace, ParamSpec, resolve_unit
from sNMO.sbi_tools.stimulus import (StimulusProtocol, align_recording_to_protocol, detect_step, resolve_subthreshold,
                                     step_protocol)

ADEX = {
    "C": [5, 350], "taum": [2, 250], "EL": [-90, -50], "VT": [-70, -20], "tauw": [1, 700], "a": [-12, 15],
    "b": [0.001, 250], "VR": [-80, -30], "DeltaT": [0.01, 15], "refrac": [0, 5],
    "units": ["pF", "ms", "mV", "mV", "ms", "nS", "pA", "mV", "mV", "ms"],
}


# ---------------------------------------------------------------- params

def test_auto_log_selection():
    ps = ParamSpace.from_constraints(ADEX, log_scale="auto")
    assert ps.log_names == ["C", "taum", "tauw", "b", "DeltaT"]
    ps1k = ParamSpace.from_constraints(ADEX, log_scale="auto", log_ratio_threshold=1000)
    assert ps1k.log_names == ["b", "DeltaT"]   # ratios 250000 and 1500
    assert ParamSpace.from_constraints(ADEX, log_scale=()).log_names == []
    assert ParamSpace.from_constraints(ADEX, log_scale=["C"]).log_names == ["C"]


def test_log_round_trip():
    ps = ParamSpace.from_constraints(ADEX, log_scale="auto")
    phys = ps.sample_physical(500, rng=1)
    assert np.all(ps.in_bounds(phys))
    theta = ps.to_theta(phys)
    j = ps.index("C")
    np.testing.assert_allclose(theta[:, j], np.log10(phys[:, j]))
    np.testing.assert_allclose(ps.to_physical(theta), phys, rtol=1e-12)
    np.testing.assert_allclose(ps.theta_low[j], np.log10(5))
    # theta samples are uniform in log space for log params
    th = ps.sample_theta(20000, rng=0)
    assert abs(np.median(th[:, j]) - 0.5 * (np.log10(5) + np.log10(350))) < 0.05


def test_constraints_and_dict_round_trip():
    ps = ParamSpace.from_constraints(ADEX, log_scale="auto", fixed={"refrac": [2, "ms"]})
    block = ps.to_constraints()
    assert list(block)[-1] == "units"
    assert "refrac" not in block
    again = ParamSpace.from_constraints(block, log_scale=ps.log_names, fixed={"refrac": [2, "ms"]})
    assert again == ps
    assert ParamSpace.from_dict(ps.to_dict()) == ps
    import json
    json.dumps(ps.to_dict())


def test_quantities_and_units():
    from brian2 import ms, pF, psiemens
    ps = ParamSpace.from_constraints(ADEX, fixed={"refrac": [2, "ms"]})
    q = ps.to_quantities(np.tile(ps.low, (3, 1)))
    assert q["C"].dim == pF.dim and q["C"].shape == (3,)
    assert np.allclose(q["C"] / pF, 5)
    assert ps.fixed_quantities()["refrac"] == 2 * ms
    assert resolve_unit("pS") == psiemens
    assert float(resolve_unit("1")) == 1.0
    with pytest.raises(ValueError):
        resolve_unit("furlong")
    assert len(ps.unit_objects()) == ps.dim


def test_param_space_errors():
    with pytest.raises(ValueError, match="units-length"):
        ParamSpace.from_constraints({"C": [1, 2], "units": []})
    with pytest.raises(ValueError, match="low > 0"):
        ParamSpace.from_constraints(ADEX, log_scale=["EL"])
    with pytest.raises(ValueError, match="Bad bounds"):
        ParamSpace([ParamSpec("x", 2, 1, "1")])
    with pytest.raises(ValueError, match="both free and fixed"):
        ParamSpace([ParamSpec("x", 1, 2, "1")], fixed={"x": [1, "1"]})


# ---------------------------------------------------------------- protocols

def test_step_protocol_shapes():
    p = step_protocol([-70, -50, 50, 70], onset=0.3, offset=1.3, duration=1.5, dt=0.1)
    assert p.currents.shape == (4, 15000)
    assert p.t.shape == (15000,)
    assert p.duration == pytest.approx(1.5)
    assert p.subthreshold == [0, 1]
    assert p.suprathreshold == [2, 3]
    i_on, i_off = 3000, 13000
    assert p.currents[0, i_on - 1] == 0 and p.currents[0, i_on] == -70
    assert p.currents[3, i_off - 1] == 70 and p.currents[3, i_off] == 0
    assert (p.currents[2] != 0).sum() == 10000
    q = StimulusProtocol.from_dict(p.to_dict())
    np.testing.assert_array_equal(q.currents, p.currents)
    assert q.fingerprint() == p.fingerprint()
    assert step_protocol([-70, 50], holding=10, subthreshold="all").currents[1, 0] == 10
    assert resolve_subthreshold([-70, -50, 50], [50]) == [2]
    assert resolve_subthreshold([-70, 50], None) == []


def test_attach_to_model():
    from sNMO.b2_model.brian2_model import brian2_model
    p = step_protocol([-50, 50], duration=0.6, onset=0.1, offset=0.5, dt=0.1)
    m = p.attach_to_model(brian2_model("adEx"))
    assert m.realC.shape == (2, 6000)
    assert m.dt == 0.1 and m._run_time == pytest.approx(0.6)
    assert m.subthresholdSweep == [0] and m.spikeSweep == [1]


# ---------------------------------------------------------------- alignment

def _synthetic_recording(amps, onset=1.02, step=1.0, total=2.5, fs=50_000, test_pulse=True):
    """50 kHz recording: test pulse at 20 ms, a step at ``onset``; V encodes amplitude and time."""
    n = int(round(total * fs))
    t = np.arange(n) / fs
    X, Y, C, spikes = [], [], [], []
    for a in amps:
        c = np.zeros(n)
        if test_pulse:
            c[(t >= 0.02) & (t < 0.03)] = -100.0
        c[(t >= onset) & (t < onset + step)] = a
        v = -70.0 + 0.1 * c + 0.001 * (t - onset)   # time-dependent ramp makes the shift testable
        X.append(t)
        Y.append(v)
        C.append(c)
        spikes.append(np.array([onset + 0.1, onset + 0.2]) if a > 0 else np.array([]))
    return np.vstack(X), np.vstack(Y), np.vstack(C), spikes


def test_detect_step_ignores_test_pulse():
    X, _, C, _ = _synthetic_recording([50])
    st = detect_step(C[0])
    assert st["amplitude"] == pytest.approx(50)
    assert X[0, st["start"]] == pytest.approx(1.02)
    assert X[0, st["stop"]] == pytest.approx(2.02)
    assert detect_step(np.zeros(100))["start"] is None


def test_alignment_reordered_shifted():
    X, Y, C, spikes = _synthetic_recording([50, -70, 70, 10, -50])
    p = step_protocol([-70, -50, 50, 70], onset=0.3, offset=1.3, duration=1.5, dt=0.1)
    al = align_recording_to_protocol(X, Y, C, p, spike_times=spikes)
    assert al.sweep_index == [1, 4, 0, 2]
    assert al.v.shape == (4, 15000)
    np.testing.assert_allclose(al.shift, 1.02 - 0.3)
    # at protocol time t the source time is t + 0.72 s
    k = 5000  # t = 0.5 s, inside the step
    np.testing.assert_allclose(al.v[:, k], -70 + 0.1 * np.array([-70, -50, 50, 70]) + 0.001 * (0.5 - 0.3), atol=1e-9)
    np.testing.assert_allclose(al.v[:, 0], -70 + 0.001 * (0.0 - 0.3), atol=1e-9)
    np.testing.assert_allclose(al.spike_times[2], [0.4, 0.5])
    assert len(al.spike_times[0]) == 0


def test_alignment_errors():
    X, Y, C, _ = _synthetic_recording([50, -70, 70])
    p = step_protocol([-70, -50, 50, 70])
    with pytest.raises(ValueError, match=r"No sweep with amplitude -50.*available amplitudes: \[-70.0, 50.0, 70.0\]"):
        align_recording_to_protocol(X, Y, C, p)
    X2, Y2, C2, _ = _synthetic_recording([-70, -50, 50, 70], step=0.5)
    with pytest.raises(ValueError, match="500.0 ms step"):
        align_recording_to_protocol(X2, Y2, C2, p)
    X3, Y3, C3, _ = _synthetic_recording([-70, -50, 50, 70], onset=0.1, total=1.6)
    with pytest.raises(ValueError, match="recording spans"):
        align_recording_to_protocol(X3, Y3, C3, p)
    # amplitude tolerance
    X4, Y4, C4, _ = _synthetic_recording([-71.5, -50, 50, 70])
    assert align_recording_to_protocol(X4, Y4, C4, p, amplitude_tol=2.0).sweep_index == [0, 1, 2, 3]
    with pytest.raises(ValueError, match="No sweep"):
        align_recording_to_protocol(X4, Y4, C4, p, amplitude_tol=1.0)


# ---------------------------------------------------------------- config / models

def test_config_merge_and_overrides():
    from sNMO.sbi_tools.config import apply_override, deep_merge, default_config, load_config
    cfg = load_config({"simulation": {"n_sims": 10}, "prior": {"fixed": {"EL": [-70, "mV"]}}},
                      overrides=["training.max_num_epochs=50", "stimulus.amplitudes=[-30, 40]", "model=adIF",
                                 "features.kwargs.smooth_ms=2", "legacy_pickles=true"])
    assert cfg["simulation"]["n_sims"] == 10 and cfg["simulation"]["chunk_size"] == 2000
    assert cfg["training"]["max_num_epochs"] == 50
    assert cfg["stimulus"]["amplitudes"] == [-30, 40]
    assert cfg["model"] == "adIF" and cfg["legacy_pickles"] is True
    assert cfg["prior"]["fixed"] == {"EL": [-70, "mV"]}
    assert cfg["features"]["kwargs"] == {"smooth_ms": 2}
    with pytest.raises(KeyError, match="simulation.nsims"):
        deep_merge(default_config(), {"simulation": {"nsims": 1}})
    with pytest.raises(KeyError, match="Unknown config key"):
        apply_override(default_config(), "training.epochs=3")


def test_model_json_round_trip():
    from brian2 import Equations
    from sNMO.b2_model import models
    from sNMO.sbi_tools.config import model_from_json, model_to_json, resolve_model
    for name in ("adEx", "asqEx", "adIF", "cadEx"):
        assert model_to_json(name) == {"builtin": name}
        d = model_to_json(getattr(models, name))         # full dict serialization
        back = model_from_json(d)
        assert back["eqs"] == getattr(models, name)["eqs"]
        assert back["input_unit"] == getattr(models, name)["input_unit"]
    custom = {"eqs": Equations("dv/dt = (EL - v)/tau : volt\nEL : volt\ntau : second"), "threshold": "v > 0*mV",
              "reset": "v = EL", "refractory": "2*ms", "method": "euler"}
    j = model_to_json(custom)
    assert model_to_json(model_from_json(j)) == j       # stable
    assert resolve_model("sNMO.b2_model.models:adIF") is models.adIF
    with pytest.raises(ValueError, match="Unknown model"):
        resolve_model("notAModel")


def test_protocol_from_file(monkeypatch):
    """Copy a protocol from a (synthetic, 50 kHz) recording; uneven sweep lengths are fine."""
    import sNMO.sbi_tools.stimulus as stim
    X, Y, C, _ = _synthetic_recording([50, -70, 70, -50])
    Xl = [X[0, :-500], X[1], X[2], X[3]]          # uneven sweeps come back as lists from the loader
    Yl = [Y[0, :-500], Y[1], Y[2], Y[3]]
    Cl = [C[0, :-500], C[1], C[2], C[3]]
    monkeypatch.setattr(stim, "load_recording", lambda path, inc=None, exc=None: (Xl, Yl, Cl))
    p = stim.protocol_from_file("cell.nwb", [-70, -50, 50, 70], dt=0.1, pre=0.3, post=0.2)
    assert p.n_sweeps == 4 and p.dt == 0.1
    assert p.onset == pytest.approx(0.3) and p.offset == pytest.approx(1.3)
    assert p.duration == pytest.approx(1.5)
    np.testing.assert_allclose(p.amplitudes, [-70, -50, 50, 70])
    assert p.subthreshold == [0, 1]
    assert p.source["source_sweeps"] == [1, 3, 0, 2]
    k_on = int(round(0.3 / 1e-4))
    np.testing.assert_allclose(p.currents[:, k_on + 10], [-70, -50, 50, 70])
    np.testing.assert_allclose(p.currents[:, k_on - 10], 0)
    with pytest.raises(ValueError, match="no sweep with amplitude 90"):
        stim.protocol_from_file("cell.nwb", [-70, 90])
    q = StimulusProtocol.from_dict(p.to_dict(include_currents=True))
    np.testing.assert_array_equal(q.currents, p.currents)
