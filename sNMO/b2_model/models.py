"""Built-in Brian2 neuron model definitions.

Models are plain dicts with required keys ``eqs``, ``threshold``, ``reset``,
``refractory``, ``method``, plus optional I/O metadata keys (see
``MODEL_DEFAULTS``). Use :func:`validate_model_dict` to check a custom model
and fill in defaults. Follow this format exactly when adding new models.
"""
from brian2 import *
import copy

# === Default values for optional model dict keys ===
# These are used by validate_model_dict() to fill in missing keys.
# When creating a custom model, any of these can be overridden in the model dict.
#: Defaults applied by :func:`validate_model_dict` for optional model-dict keys.
MODEL_DEFAULTS = {
    'input_var': 'in_current',   # TimedArray variable name referenced in equations
    'input_unit': pamp,          # Brian2 unit to multiply raw input data by
    'output_var': 'v',           # Primary state variable for comparison / recording
    'output_unit': mV,           # Brian2 unit to divide sim output by for raw comparison
    'record_vars': ['v'],        # State variables to record via StateMonitor
    'init_var': {},              # Initial conditions: str → copy from var, numeric → set directly
}

#: Keys every model dict must define.
REQUIRED_KEYS = {'eqs', 'threshold', 'reset', 'refractory', 'method'}


def validate_model_dict(model_dict):
    """Validate a model dict and fill in missing optional keys with defaults.

    Required keys: eqs, threshold, reset, refractory, method.
    Optional keys with defaults: input_var, input_unit, output_var, output_unit,
    record_vars, init_var.

    Parameters
    ----------
    model_dict : dict
        Candidate model definition.

    Returns
    -------
    dict
        New dict with defaults filled in (the original is not mutated).

    Raises
    ------
    ValueError
        If any required key is missing.
    """
    missing = REQUIRED_KEYS - set(model_dict.keys())
    if missing:
        raise ValueError(f"Model dict is missing required keys: {missing}")
    out = copy.copy(model_dict)
    for key, default in MODEL_DEFAULTS.items():
        if key not in out:
            out[key] = copy.copy(default) if isinstance(default, (list, dict)) else default
    return out


# ============================================================
# Built-in single-neuron models
# ============================================================

#: Adaptive exponential integrate-and-fire (AdEx; Brette & Gerstner 2005).
adEx = dict(
    eqs=Equations('''
        dv/dt = ( gL*(EL-v) + gL*DeltaT*exp((v - VT)/DeltaT) + I - w ) * (1./C) : volt (unless refractory)
        dw/dt = ( a*(v - EL) - w ) / tauw : amp (unless refractory)
        Vcut = VT + (DeltaT * 5) : volt 
        gL = C/taum : siemens
        tauw : second
        a : siemens
        b : amp
        C : farad
        taum : second
        EL : volt
        VT : volt
        VR : volt
        DeltaT : volt
        refrac : second
        I = in_current(t) : amp
        '''),
    threshold='v>Vcut',
    reset='v=VR; w+=b',
    refractory='refrac',
    method='euler',
    init_var=dict(v='EL'),
    # I/O metadata (explicit — matches defaults)
    input_var='in_current',
    input_unit=pamp,
    output_var='v',
    output_unit=mV,
    record_vars=['v'],
)

#: AdEx variant with an adaptive (slowly recovering) spike threshold ``vc``.
asqEx = dict(
    eqs=Equations('''
        dv/dt = ( gL*(EL-v) + gL*DeltaT*exp((v - vc)/DeltaT) + I - w ) * (1./C) : volt (unless refractory)
        dw/dt = ( a*(v - EL) - w ) / tauw : amp (unless refractory)
        dvc/dt = (VT - vc) / tauVT : volt (unless refractory)
        Vcut = VT + (DeltaT * 5) : volt (constant over dt)
        gL = C/taum : siemens (constant over dt)
        tauw : second
        tauVT : second
        a : siemens
        b : amp
        C : farad
        taum : second
        EL : volt
        VT : volt
        VR : volt
        DeltaT : volt
        refrac : second
        bVT : volt
        I = in_current(t) : amp
        '''),
    threshold='v>Vcut',
    reset='v=VR; w+=b; vc+=bVT',
    refractory='refrac',
    method='euler',
    init_var=dict(vc='VT', v='EL'),
    input_var='in_current',
    input_unit=pamp,
    output_var='v',
    output_unit=mV,
    record_vars=['v'],
)

#: Adaptive leaky integrate-and-fire (no exponential spike-initiation term).
adIF = dict(
    eqs=Equations('''
        dv/dt = ( gL*(EL-v) + I - w ) * (1./C) : volt (unless refractory)
        dw/dt = ( a*(v - ELa) - w ) / tauw : amp (unless refractory)
        tauw : second
        a : siemens
        b : amp
        C : farad
        taum : second
        gL : siemens
        EL : volt
        VT : volt
        VR : volt
        ELa : volt
        refrac : second
        I = in_current(t) : amp
        '''),
    threshold='v>VT',
    reset='v=VR; w+=b',
    refractory='refrac',
    method='euler',
    init_var=dict(v='EL'),
    input_var='in_current',
    input_unit=pamp,
    output_var='v',
    output_unit=mV,
    record_vars=['v'],
)

#: Conductance-based adaptation AdEx (adaptation as a conductance ``w`` toward ``Ea``).
cadEx = dict(
    eqs=Equations('''
        dv/dt = ( gL*(EL-v) + gL*DeltaT*exp((v - VT)/DeltaT) + w*(Ea - v) + I ) * (1./C) : volt
        dw/dt = ( a/(1 + exp((Va - v)/DeltaA)) - w ) / tauw : siemens
        tauw : second
        a : siemens
        b : siemens
        C : farad
        taum : second
        gL : siemens
        EL : volt
        Ea : volt
        Va : volt
        VT : volt
        VR : volt
        Vcut : volt
        DeltaT : volt
        DeltaA : volt
        refrac : second
        I = in_current(t) : amp
        '''),
    threshold='v>Vcut',
    reset='v=VR; w+=b',
    refractory='refrac',
    method='euler',
    init_var=dict(v='EL'),
    input_var='in_current',
    input_unit=pamp,
    output_var='v',
    output_unit=mV,
    record_vars=['v'],
)
