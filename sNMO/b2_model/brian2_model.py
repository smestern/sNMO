"""Model-agnostic Brian2 simulation wrapper used by the optimizers.

Provides :class:`brian2_model` (attach real data, run batched simulations,
derive parameters from data) and :class:`genModel` (AST-based optimization of
arbitrary Python functions).
"""
import logging
import warnings
import ast
import numpy as np
from brian2 import *
from . import models as models
from .models import validate_model_dict

logger = logging.getLogger(__name__)

# Keys that set_params() must never overwrite
_PROTECTED_KEYS = frozenset({
    '_model', '_input_var', '_input_unit', '_output_var', '_output_unit',
    '_record_vars', '_optimizable_params', '_protected_keys',
})


class brian2_model(object):
    """Model-agnostic Brian2 single-neuron simulation wrapper.

    Supports any Brian2 model dict. The model dict must contain the required keys
    (eqs, threshold, reset, refractory, method) and may optionally specify I/O
    metadata (input_var, input_unit, output_var, output_unit, record_vars, init_var).
    See ``models.validate_model_dict`` for defaults.

    Parameters
    ----------
    model : str or dict
        Either a name of a built-in model (e.g. 'adEx') or a custom model dict.
    param_dict : dict, optional
        Initial parameter values. Keys matching NeuronGroup state variables will
        be injected at simulation time.
    """

    def __init__(self, model='adEx', param_dict=None):
        ## Default Values
        self.N = 1
        self._run_time = 3
        # Optional integration / recording timesteps (ms). None keeps the
        # historical behaviour: integrate on Brian2's defaultclock and record
        # at the data dt (``self.dt``).
        self.sim_dt = None
        self.record_dt = None

        # Load and validate the model dict
        if isinstance(model, str):
            raw = getattr(models, model)
        elif isinstance(model, dict):
            raw = model
        else:
            raise ValueError("Model must be a string or a dict, not {}".format(type(model)))
        self._model = validate_model_dict(raw)

        # Resolve I/O config from the (now-validated) model dict
        self._resolve_model_config()

        # Apply user-supplied params
        if param_dict is not None:
            self.set_params(param_dict)

        # Auto-discover tuneable parameters from the model equations
        self._optimizable_params = self._get_optimizable_params()

    # ------------------------------------------------------------------
    # Model config resolution
    # ------------------------------------------------------------------

    def _resolve_model_config(self):
        """Read optional I/O keys from the validated model dict into instance attrs."""
        self._input_var = self._model['input_var']
        self._input_unit = self._model['input_unit']
        self._output_var = self._model['output_var']
        self._output_unit = self._model['output_unit']
        self._record_vars = list(self._model['record_vars'])

    # ------------------------------------------------------------------
    # Simulation
    # ------------------------------------------------------------------

    def run_sim(self, sweepNumber=None, param_dict=None):
        """Run a single-sweep simulation and return (SpikeMonitor, StateMonitor).

        Parameters
        ----------
        sweepNumber : int, optional
            Sweep index into ``self.realC``. If None, uses ``self.activeSweep``.
        param_dict : dict, optional
            Parameter overrides applied before simulation.
        """
        if param_dict is not None:
            self.set_params(param_dict)
        if sweepNumber is not None:
            self.activeSweep = sweepNumber

        start_scope()
        temp_in = self.realC[self.activeSweep, :]

        # Build the TimedArray — the variable name must match the one in the equations
        # Brian2 resolves the TimedArray by name at NeuronGroup creation
        ta_namespace = {self._input_var: TimedArray(values=temp_in * self._input_unit, dt=self.dt * ms)}

        P = NeuronGroup(
            self.N,
            model=self._model['eqs'],
            threshold=self._model['threshold'],
            reset=self._model['reset'],
            refractory=self._model['refractory'],
            method=self._model['method'],
            namespace=ta_namespace,
            dt=self.sim_dt * ms if getattr(self, 'sim_dt', None) else None,
        )

        # Inject matching parameters from self.__dict__ into the NeuronGroup state
        var_dict = P.get_states(read_only_variables=False)
        res_dict = self._find_matching_properties(var_dict, self.__dict__)
        P.set_states(res_dict)

        # Apply init_var overrides
        if self._model.get('init_var'):
            for key, val in self._model['init_var'].items():
                if isinstance(val, str):
                    P.set_states({key: P.get_states(vars=[val])[val]})
                elif isinstance(val, (float, int)):
                    P.set_states({key: val})

        # Monitors
        M = SpikeMonitor(P)
        record_dt = getattr(self, 'record_dt', None) or self.dt
        V = StateMonitor(P, self._record_vars, record=True, dt=record_dt * ms, when='start')
        run(self._run_time * second)
        return M, V

    def run_batch(self, sweeps, param_dict=None):
        """Run ``run_sim`` for each sweep index and return structured results.

        Parameters
        ----------
        sweeps : array-like of int
            Sweep indices to simulate.
        param_dict : dict, optional
            Parameter overrides applied once before the batch.

        Returns
        -------
        dict : {sweep_idx: {'spikes': SpikeMonitor, 'traces': StateMonitor}}
        """
        if param_dict is not None:
            self.set_params(param_dict)
        results = {}
        for s in np.asarray(sweeps):
            spikes, traces = self.run_sim(sweepNumber=int(s))
            results[int(s)] = {'spikes': spikes, 'traces': traces}
        return results

    def get_output_trace(self, state_monitor, neuron_idx=None):
        """Extract the primary output variable from a StateMonitor in raw units.

        Parameters
        ----------
        state_monitor : brian2.StateMonitor
            Monitor returned by ``run_sim``.
        neuron_idx : int or None
            If None, returns the full array for all neurons (shape: N x T).
            If int, returns a 1-D array for that neuron.

        Returns
        -------
        np.ndarray
            Output trace divided by ``self._output_unit`` (e.g. mV → raw float).
        """
        raw = getattr(state_monitor, self._output_var)
        if neuron_idx is not None:
            return np.asarray(raw[neuron_idx] / self._output_unit)
        return np.asarray(raw[:] / self._output_unit)

    # ------------------------------------------------------------------
    # Data management
    # ------------------------------------------------------------------

    def add_real_data(self, realX, realY, realC, spike_times, subthresholdsweep=None, spikesweep=None):
        """Attach experimental data for fitting.

        Parameters
        ----------
        realX : ndarray, shape (n_sweeps, n_timepoints) — time in seconds
        realY : ndarray, shape (n_sweeps, n_timepoints) — recorded output in raw units (e.g. mV)
        realC : ndarray, shape (n_sweeps, n_timepoints) — input stimulus in raw units (e.g. pA)
        spike_times : list of arrays — spike times per sweep in seconds
        subthresholdsweep : list of int — sweep indices without spiking
        spikesweep : list of int — sweep indices with spiking
        """
        self.realX = realX
        self.realY = realY
        self.realC = realC
        self.spike_times = spike_times
        self.subthresholdSweep = subthresholdsweep if subthresholdsweep is not None else [0]
        self.spikeSweep = spikesweep if spikesweep is not None else [5]

    # ------------------------------------------------------------------
    # Parameter derivation (extensible)
    # ------------------------------------------------------------------

    def build_params_from_data(self, derivations=None):
        """Derive model parameters from attached data.

        Parameters
        ----------
        derivations : list of callables, optional
            Each callable has signature ``fn(model) -> None`` and mutates the model
            in place.  If None, defaults to the standard derivation chain
            (dt, EL, VT, spike_times, FI curve).
        """
        if derivations is None:
            derivations = [derive_dt, derive_el, derive_vt, derive_spike_times, derive_fi]
        for fn in derivations:
            fn(self)

    # ------------------------------------------------------------------
    # Parameter management
    # ------------------------------------------------------------------

    def set_params(self, param_dict):
        """Set parameters, protecting internal keys from overwrite."""
        for key, val in param_dict.items():
            if key in _PROTECTED_KEYS:
                logger.debug("Skipping protected key '%s' in set_params", key)
                continue
            setattr(self, key, val)

    def get_params(self):
        return self.__dict__

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    def _get_optimizable_params(self):
        """Discover tuneable parameters by constructing a temporary NeuronGroup.

        Returns a dict of ``{param_name: {'default': value, 'unit': dim_or_None}}``.
        Computed / derived variables (those defined with ``=`` in equations) are excluded.
        """
        # Find variable names that are computed (have an expression with '=')
        computed_vars = set()
        for eq in self._model['eqs'].values():
            if eq.type == 'subexpression' or (hasattr(eq, 'expr') and eq.expr is not None and eq.type != 'differential_equation' and eq.type != 'parameter'):
                computed_vars.add(eq.varname)

        start_scope()
        ngrp = NeuronGroup(
            1,
            model=self._model['eqs'],
            threshold=self._model['threshold'],
            reset=self._model['reset'],
            refractory=self._model['refractory'],
            method=self._model['method'],
        )
        variables = ngrp.get_states(read_only_variables=False)
        optimizable = {}
        for key, val in variables.items():
            if key in computed_vars:
                continue
            if isinstance(val, Quantity):
                optimizable[key] = {'default': val, 'unit': val.dim}
            else:
                optimizable[key] = {'default': val, 'unit': None}
        return optimizable

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _find_matching_properties(dict_1, dict_2):
        """Return items from dict_2 whose keys also appear in dict_1."""
        keys1 = set(dict_1.keys())
        return {k: v for k, v in dict_2.items() if k in keys1}

    # ------------------------------------------------------------------
    # === Deprecated methods (thin wrappers for backward-compat) ===
    #
    # These delegate to standalone functions in ``objectives.py``. They will
    # be removed in a future release. Prefer importing from b2_model.objectives.
    # ------------------------------------------------------------------

    # Keep old name aliases so existing callers don't immediately break
    def run_current_sim(self, sweepNumber=None, param_dict=None):
        """Deprecated — use ``run_sim()``."""
        return self.run_sim(sweepNumber=sweepNumber, param_dict=param_dict)

    def run_current_sweep(self, sweepNumber, param_dict=None):
        """Deprecated — use ``run_sim(sweepNumber=...)``."""
        return self.run_sim(sweepNumber=sweepNumber, param_dict=param_dict)

    def find_matching_properites(self, dict_1, dict_2):
        """Deprecated — typo preserved for back-compat; use ``_find_matching_properties``."""
        return self._find_matching_properties(dict_1, dict_2)

    def opt_spikes(self, param_dict, use_stored_spikes=False):
        """Deprecated — use ``objectives.spike_distance()``."""
        from .objectives import spike_distance
        return spike_distance(self, param_dict)

    def opt_trace(self, param_dict, during_stim=True):
        """Deprecated — use ``objectives.trace_mse()``."""
        from .objectives import trace_mse
        return trace_mse(self, param_dict, during_stim=during_stim)

    def opt_trace_and_spike_mse(self, param_dict):
        """Deprecated — use ``objectives.combined_error()``."""
        return self.opt_full_mse(param_dict)

    def opt_full_mse(self, param_dict):
        """Deprecated — use ``objectives.combined_error()``."""
        from .objectives import combined_error
        return combined_error(self, param_dict)

    def opt_FI(self, param_dict=None, log_scale=False):
        """Deprecated — use ``objectives.fi_error()``."""
        from .objectives import fi_error
        return fi_error(self, param_dict, log_scale=log_scale)

    def build_FI_curve(self, param_dict=None):
        """Deprecated — use ``objectives.build_fi_curve()``."""
        from .objectives import build_fi_curve
        return build_fi_curve(self, param_dict)

    def build_feature_curve(self, param_dict):
        """Deprecated — use ``objectives.build_feature_curve()``."""
        from .objectives import build_feature_curve
        return build_feature_curve(self, param_dict)

    # Legacy typo alias
    @property
    def _optimiziable_params(self):
        return self._optimizable_params

    @_optimiziable_params.setter
    def _optimiziable_params(self, value):
        self._optimizable_params = value

    def _detect_real_spikes(self):
        from ..utils.snm_utils import detect_spike_times
        return detect_spike_times(self.realX, self.realY, self.realC)

    def _compute_real_fi(self):
        from ..utils.snm_utils import compute_FI_curve
        self.bins = np.logspace(0, 3, 50)
        self.realFI, self.realISI = compute_FI_curve(self.spike_times, self._run_time)
        self.realISIHist = _compute_sweepwise_isi_hist(self.spike_times, self._run_time, self.bins)


# ============================================================
# Standalone derivation functions for build_params_from_data()
# ============================================================

def _compute_sweepwise_isi_hist(spike_times, run_time, bins):
    """Compute per-sweep ISI histograms. Utility used by derive_fi and _compute_real_fi."""
    hists = []
    for st in spike_times:
        if len(st) > 1:
            isi = np.diff(np.asarray(st)) * 1000  # convert s → ms
            hists.append(np.histogram(isi, bins=bins)[0])
        else:
            hists.append(np.zeros(len(bins) - 1))
    return np.vstack(hists)

def derive_dt(model):
    """Set ``model.dt`` (ms) from the real time array."""
    from ..utils.snm_utils import compute_dt
    model.dt = compute_dt(model.realX)

def derive_el(model):
    """Set ``model.EL`` (resting potential) from the real voltage data."""
    from ..utils.snm_utils import compute_rmp
    model.EL = compute_rmp(model.realY, model.realC)

def derive_vt(model):
    """Set ``model.VT`` (spike threshold) from the spiking sweeps."""
    from ..utils.snm_utils import compute_threshold
    model.VT = compute_threshold(model.realX, model.realY, model.realC, model.spikeSweep)

def derive_spike_times(model):
    """Set ``model.spike_times`` (seconds, per sweep) via spike detection."""
    from ..utils.snm_utils import detect_spike_times
    model.spike_times = detect_spike_times(model.realX, model.realY, model.realC)

def derive_fi(model):
    """Set ``model.realFI``, ``realISI``, and ``realISIHist`` from spike times."""
    from ..utils.snm_utils import compute_FI_curve
    model.bins = np.logspace(0, 3, 50)
    model.realFI, model.realISI = compute_FI_curve(model.spike_times, model._run_time)
    model.realISIHist = _compute_sweepwise_isi_hist(model.spike_times, model._run_time, model.bins)


# ============================================================
# genModel — AST-based generic function optimizer (unchanged)
# ============================================================




class genModel(object):
    """Generic optimizer wrapper for arbitrary Python functions.

    Parses a function (or a file of functions) with ``ast``/``inspect`` to
    discover its optimizable arguments. Separate from the Brian2 workflow.

    Parameters
    ----------
    file : str, optional
        Path to a Python source file to scan for functions.
    func : callable, optional
        Function to wrap directly.
    kwargs : dict, optional
        Fixed keyword arguments for the wrapped function.
    """
    def __init__(self, file=None, func=None, kwargs={}) -> None:
        #if the user passes in a file, we will parse the file and find the function(s) in the file
        #if the user passes in a function, we will use that function

        if file is not None:
            self._file = file
            self._get_funcs_from_file()
        else:
            raise ValueError("Must pass in a file")
        
        if isinstance(func, str):
            self._func = func
        
        self._kwargs = kwargs
    
    def _get_funcs_from_file(self):
        #this function will parse the file and find the function(s) in the file
        #it will return a list of functions
        with open(self._file, 'r') as f: #parse the file as a string
            file_contents = f.read()
        self._tree = ast.parse(file_contents) #then parse with ast


        self._func_list = [node for node in self._tree.body if isinstance(node, ast.FunctionDef)]
        logger.debug("Found {} functions in file {}".format(len(self._func_list), self._file))

        self.funcs = {func.name: {'func':func} for func in self._func_list}
        for func in self._func_list:
            self.funcs[func.name].update(self._get_func_attrs(func))
        
    def _get_func_attrs(self, func):
        #this function will take in a function and return a dictionary of attributes, including the number of arguments, the names of the arguments, and the return types
        #we will use the ast module to parse the function and find the number of arguments and the names of the arguments
        #ast will also allow us to find the return type of the function
        #we will return a dictionary of attributes

        #get the number of arguments
        num_args = len(func.args.args)
        #get the names of the arguments
        arg_names = [arg.arg for arg in func.args.args]
        #get the return type by walking through the body of the function and finding the return statement
        for node in ast.walk(func):
            if isinstance(node, ast.Return):
                return_type = node.value
        #return the attributes
        return {'num_args': num_args, 'arg_names': arg_names, 'return_type': return_type}
