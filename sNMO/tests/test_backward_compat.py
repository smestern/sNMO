"""Test backward compatibility with existing test pattern and built-in adEx model."""
import traceback
import sys
import brian2
brian2.prefs.codegen.target = 'numpy'

try:
    from sNMO.b2_model.brian2_model import brian2_model
    # explicit imports: `from brian2 import *` also imports brian2.test, which
    # pytest would collect and run as Brian2's entire test suite
    from brian2 import Equations, mV, ms, nS, pA, pF
    import numpy as np

    # Test 1: Existing test pattern (from test_simple_fit.py)
    print("Test 1: Built-in adEx model with param_dict...")
    model_1 = brian2_model(param_dict={
        'C': 90*pF, 'EL': -69*mV, 'taum': 100*ms, 'a': 3*nS, 'b': 100*pA,
        'DeltaT': 1*mV, 'tauw': 100*ms, 'refrac': 2*ms, 'VT': -50*mV,
        'VR': -60*mV, 'gL': 9*nS,
    })
    stim = np.random.rand(30000) * 20
    stim = stim.reshape(1, -1)
    model_1.add_real_data(np.arange(0, 1000, 0.1) * ms, np.zeros(stim.shape), stim,
                          spike_times=np.arange(0, 1000, 100) * ms)
    model_1.dt = 0.1
    M, V = model_1.run_current_sim(sweepNumber=0)
    print(f"  {M.num_spikes} spikes, trace shape: {V.v.shape}")

    # Test 2: Protected keys cannot be overwritten
    print("\nTest 2: Protected keys in set_params...")
    old_model = model_1._model
    model_1.set_params({'_model': 'should_not_overwrite', 'EL': -65*mV})
    assert model_1._model is old_model, "FAIL: _model was overwritten!"
    assert model_1.EL == -65*mV, "FAIL: EL was not updated!"
    print("  Protected keys work correctly")

    # Test 3: _optimiziable_params typo alias
    print("\nTest 3: Typo alias _optimiziable_params...")
    assert model_1._optimiziable_params is model_1._optimizable_params
    print("  Alias works correctly")

    # Test 4: validate_model_dict fills defaults
    print("\nTest 4: validate_model_dict...")
    from sNMO.b2_model.models import validate_model_dict
    minimal = {
        'eqs': Equations('dv/dt = -v/tau : volt\n tau : second'),
        'threshold': 'v > 0*mV',
        'reset': 'v = 0*mV',
        'refractory': '1*ms',
        'method': 'euler',
    }
    validated = validate_model_dict(minimal)
    assert 'input_var' in validated
    assert validated['input_var'] == 'in_current'
    assert validated['output_var'] == 'v'
    print(f"  Defaults filled: input_var={validated['input_var']}, output_var={validated['output_var']}")

    # Test 5: cadEx model works too
    print("\nTest 5: cadEx model (different built-in)...")
    from sNMO.b2_model import models
    m_cad = brian2_model(model='cadEx')
    print(f"  cadEx optimizable params: {list(m_cad._optimizable_params.keys())}")
    print(f"  cadEx record_vars: {m_cad._record_vars}")

    # Test 6: Import from __init__
    print("\nTest 6: Import from b2_model package...")
    from sNMO.b2_model import brian2_model as bm_class, objectives
    print(f"  objectives module functions: {[x for x in dir(objectives) if not x.startswith('_')]}")

    print("\n=== ALL BACKWARD COMPAT TESTS PASSED ===")

except Exception:
    traceback.print_exc()
    sys.exit(1)
