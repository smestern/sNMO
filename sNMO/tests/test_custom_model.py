"""Quick test of the refactored brian2_model with a custom model dict."""
import traceback
import sys

# Use numpy codegen to avoid Cython stdout handle issues in terminal
import brian2
brian2.prefs.codegen.target = 'numpy'

try:
    from sNMO.b2_model.brian2_model import brian2_model
    from brian2 import Equations, nA, mV, ohm, ms
    import numpy as np

    custom = {
        'eqs': Equations('''
            dv/dt = (EL - v + R * in_current(t)) / tau : volt (unless refractory)
            EL : volt
            R : ohm
            tau : second
        '''),
        'threshold': 'v > -50*mV',
        'reset': 'v = EL',
        'refractory': '2*ms',
        'method': 'euler',
        'input_var': 'in_current',
        'input_unit': nA,
        'output_var': 'v',
        'output_unit': mV,
    }
    print("Creating model...")
    m = brian2_model(model=custom, param_dict={'EL': -70*mV, 'R': 100e6*ohm, 'tau': 20*ms})
    print(f"Model created. Input var: {m._input_var}, Output var: {m._output_var}")

    stim = np.zeros((1, 30000))
    stim[0, 5000:25000] = 0.5
    m.add_real_data(
        realX=np.linspace(0, 3, 30000).reshape(1, -1),
        realY=np.zeros((1, 30000)),
        realC=stim,
        spike_times=[np.array([])],
    )
    m.dt = 0.1
    print("Running simulation...")
    M, V = m.run_sim(sweepNumber=0)
    trace = m.get_output_trace(V, neuron_idx=0)
    print(f"Trace shape: {trace.shape}")
    print(f"Min/Max voltage: {trace.min():.2f} / {trace.max():.2f}")
    print(f"Num spikes: {M.num_spikes}")

    # Test backward compat
    M2, V2 = m.run_current_sim(sweepNumber=0)
    print(f"Backward compat run_current_sim: {M2.num_spikes} spikes")

    # Test run_batch
    results = m.run_batch([0])
    print(f"run_batch keys: {list(results.keys())}")

    print("\nSUCCESS: All tests passed!")

except Exception:
    traceback.print_exc()
    sys.exit(1)
