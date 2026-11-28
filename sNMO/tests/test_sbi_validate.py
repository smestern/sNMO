"""Constraint validator (no sbi needed)."""
import copy

import pytest

from sNMO.sbi_tools.params import ParamSpace
from sNMO.sbi_tools.validate import ERROR, WARNING, format_issues, raise_for_issues, validate_constraints

# Blocks as they were in optimizer_settings.json at v0.5-frozen.
OLD_CADEX = {
    "C": [5, 350], "taum": [2, 250], "EL": [-90, -50], "VT": [-70, -20], "tauw": [1, 700], "a": [-12, 15],
    "b": [0.001, 250], "VR": [-80, -30], "DeltaT": [0.01, 15], "refrac": [0, 5],
    "units": ["pF", "ms", "mV", "mV", "ms", "nS", "pA", "mV", "mV", "ms"],
}
OLD_ADIF = {
    "C": [5, 350], "taum": [2, 250], "EL": [-90, -50], "VT": [-70, 0], "tauw": [1, 900], "a": [-2, 5],
    "b": [0.001, 950], "VR": [-80, 0], "refrac": [0, 5], "ELa": [-90, -50],
    "units": ["pF", "ms", "mV", "mV", "ms", "nS", "pA", "mV", "ms", "mV"],
}
ADEX = {
    "C": [5, 350], "taum": [2, 250], "EL": [-90, -50], "VT": [-70, -20], "tauw": [1, 700], "a": [-12, 15],
    "b": [0.001, 250], "VR": [-80, -30], "DeltaT": [0.01, 15], "refrac": [0, 5],
    "units": ["pF", "ms", "mV", "mV", "ms", "nS", "pA", "mV", "mV", "ms"],
}


def codes(issues, level=None):
    return {(i.code, i.param) for i in issues if level is None or i.level == level}


def test_old_cadex_block():
    issues = validate_constraints("cadEx", OLD_CADEX)
    errs = codes(issues, ERROR)
    assert ("dim-mismatch", "b") in errs
    assert ("unconstrained-zero-div", "DeltaA") in errs
    warns = codes(issues, WARNING)
    for p in ("gL", "Ea", "Va", "Vcut"):
        assert ("unconstrained", p) in warns, format_issues(issues)
    assert ("unused", "taum") in warns
    with pytest.raises(ValueError, match="dim-mismatch"):
        raise_for_issues(issues)


def test_old_adif_block():
    issues = validate_constraints("adIF", OLD_ADIF)
    assert not codes(issues, ERROR), format_issues(issues)
    warns = codes(issues, WARNING)
    assert ("unconstrained", "gL") in warns
    assert ("unused", "taum") in warns


def test_adex_constraint_on_subexpression_and_state():
    block = copy.deepcopy(ADEX)
    units = block.pop("units")
    block["gL"] = [1, 10]
    block["v"] = [-80, -40]
    block["units"] = units + ["nS", "mV"]
    errs = codes(validate_constraints("adEx", block), ERROR)
    assert ("not-a-parameter", "gL") in errs
    assert ("not-a-parameter", "v") in errs


def test_units_length():
    block = copy.deepcopy(ADEX)
    block["units"] = block["units"][:-1]
    issues = validate_constraints("adEx", block)
    assert ("units-length", None) in codes(issues, ERROR)
    # unit checks are skipped, so nothing else is blamed on the shifted units
    assert not any(i.code == "dim-mismatch" for i in issues)


def test_other_errors():
    block = copy.deepcopy(ADEX)
    block["units"][0] = "furlong"          # C
    block["EL"] = [-50, -90]               # reversed
    issues = validate_constraints("adEx", block, log_scale=["VT"])
    errs = codes(issues, ERROR)
    assert ("bad-unit", "C") in errs
    assert ("bad-bounds", "EL") in errs
    assert ("log-nonpositive", "VT") in errs

    extra = copy.deepcopy(ADEX)
    u = extra.pop("units")
    extra["nonsense"] = [0, 1]
    extra["units"] = u + ["1"]
    assert ("unknown-param", "nonsense") in codes(validate_constraints("adEx", extra), ERROR)


def test_adex_block_is_clean():
    issues = validate_constraints("adEx", ADEX)
    assert not issues, format_issues(issues)


def test_euler_stiff_warning():
    block = {"C": [5, 350], "taum": [9, 250], "EL": [-90, -50], "VT": [-70, -20], "tauw": [1, 500], "a": [-2, 5],
             "b": [0.001, 100], "VR": [-80, -30], "DeltaT": [0.5, 5], "bVT": [-5, 5], "tauVT": [0.00001, 500],
             "refrac": [0, 5], "units": ["pF", "ms", "mV", "mV", "ms", "nS", "pA", "mV", "mV", "mV", "ms", "ms"]}
    issues = validate_constraints("asqEx", block, sim_dt_ms=0.1)
    assert ("euler-stiff", "tauVT") in codes(issues, WARNING)
    # refrac starts at 0 but only appears in `refractory`, not in the dynamics
    assert ("euler-stiff", "refrac") not in codes(issues)
    assert not codes(issues, ERROR)


def test_param_space_and_fixed():
    ps = ParamSpace.from_constraints(ADEX, log_scale="auto", fixed={"EL": [-70, "mV"]})
    assert "EL" not in ps.names
    assert not validate_constraints("adEx", param_space=ps)
    bad = validate_constraints("adEx", param_space=ps, fixed={"Vcut": [0, "mV"]})
    assert ("not-a-parameter", "Vcut") in codes(bad, ERROR)
    sub = validate_constraints("adEx", param_space=ps, fixed={"gL": [1, "nS"]})
    assert ("not-a-parameter", "gL") in codes(sub, ERROR)
    both = validate_constraints("adEx", param_space=ps, fixed={"VR": [-60, "mV"]})
    assert ("bad-bounds", "VR") in codes(both, ERROR)
    wrong_dim = validate_constraints("adEx", param_space=ParamSpace.from_constraints(ADEX, fixed={"VR": [1, "ms"]}))
    assert ("dim-mismatch", "VR") in codes(wrong_dim, ERROR)


def test_custom_model_dict():
    from brian2 import Equations, mV, nA
    custom = {
        "eqs": Equations("""
            dv/dt = (EL - v + R * in_current(t)) / tau : volt (unless refractory)
            EL : volt
            R : ohm
            tau : second
        """),
        "threshold": "v > -50*mV", "reset": "v = EL", "refractory": "2*ms", "method": "euler",
        "input_unit": nA, "output_unit": mV,
    }
    ok = {"EL": [-80, -60], "R": [50, 500], "tau": [5, 50], "units": ["mV", "Mohm", "ms"]}
    assert not codes(validate_constraints(custom, ok), ERROR)
    missing_tau = {"EL": [-80, -60], "R": [50, 500], "units": ["mV", "Mohm"]}
    assert ("unconstrained-zero-div", "tau") in codes(validate_constraints(custom, missing_tau), ERROR)


def test_packaged_blocks_have_no_errors():
    from sNMO.sbi_tools.config import load_optimizer_settings
    settings = load_optimizer_settings()
    assert set(settings["constraints"]) == {"adEx", "asqEx", "adIF", "cadEx"}
    for name, block in settings["constraints"].items():
        issues = validate_constraints(name, block)
        assert not codes(issues, ERROR), f"{name}:\n{format_issues(issues)}"
    # the corrected blocks are clean; asqEx keeps its (expected) tauVT stiffness warning
    assert not validate_constraints("adIF", settings["constraints"]["adIF"])
    assert not validate_constraints("cadEx", settings["constraints"]["cadEx"])
    assert codes(validate_constraints("asqEx", settings["constraints"]["asqEx"])) == {("euler-stiff", "tauVT")}
    assert settings["sbi"] == {"prefit_posterior": None, "rounds": 150, "log_scale": []}
