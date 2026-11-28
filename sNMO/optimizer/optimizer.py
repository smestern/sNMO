"""Multi-backend optimizer with a unified ask/tell interface.

Provides the :func:`snmOptimizer` factory dispatching to Nevergrad (``ng``),
scikit-optimize (``skopt``), SBI (``sbi``), or Ax (``ax``) backends. All
backends implement ``ask()`` / ``tell()`` / ``get_result()`` and convert raw
floats to Brian2 quantities via ``attach_units()``.
"""
import logging
import sys

logging.basicConfig(stream=sys.stdout, level=logging.INFO) #trying to log brian2 errors

import argparse
import os
from collections import OrderedDict
from pickle import load as pkl_load

import nevergrad as ng
import nevergrad.common.typing as tp
import pandas as pd
from brian2 import *
from joblib import dump, load
from skopt import Optimizer, space
from joblib import Parallel, delayed

from ..utils import *
from ..sbi_tools.params import ParamSpace, resolve_unit
import time
import warnings

# --- Optional: SBI + torch ---
try:
    import torch
    from sbi.inference import NPE
    from sbi.neural_nets import posterior_nn
    from sbi.utils import BoxUniform, RestrictedPrior
    sbi_loaded = True
    default_dtype = torch.float32
except ImportError as _sbi_exc:
    logging.warning("SBI backend unavailable (%s: %s). Install with: pip install sNMO[sbi]",
                    type(_sbi_exc).__name__, _sbi_exc)
    sbi_loaded = False
    default_dtype = None

# --- Optional: Ax ---
try:
    import torch
    from ax import *
    from ax.service.ax_client import AxClient
    from ax.modelbridge.generation_strategy import GenerationStrategy, GenerationStep
    from ax.modelbridge.registry import Models
    ax_loaded = True
except ImportError:
    logging.warning("Ax not installed. Install with: pip install sNMO[ax]")
    ax_loaded = False

TBPSAwithHam = ng.optimizers.Chaining([ng.optimizers.ScrHammersleySearch, ng.optimizers.NaiveTBPSA], ["num_workers"])
DEwithHam = ng.optimizers.Chaining([ng.optimizers.ScrHammersleySearch, ng.optimizers.TwoPointsDE], ["num_workers"])



def snmOptimizer(params_dict, batch_size, rounds, parallel_jobs=1, backend='ng', nevergrad_kwargs={}, skopt_kwargs={}, nevergrad_opt=DEwithHam, sbi_kwargs={}):
    """Backend-agnostic optimizer factory.

    Allows easy switching between optimization backends; the returned
    optimizer handles returning parameters in the form Brian2 models expect
    (with units attached).

    Parameters
    ----------
    params_dict : dict
        Parameter constraints as ``{name: [low, high]}`` pairs, plus a
        ``'units'`` key listing Brian2 unit names for each parameter.
    batch_size : int
        Number of candidate parameter sets evaluated per round.
    rounds : int
        Number of ask/tell rounds (budget = rounds * batch_size).
    parallel_jobs : int, optional
        Number of parallel evaluation jobs, by default 1.
    backend : {'ng', 'skopt', 'sbi', 'ax'}, optional
        Optimization backend, by default 'ng'.
    nevergrad_kwargs : dict, optional
        Extra kwargs for the Nevergrad optimizer.
    skopt_kwargs : dict, optional
        Extra kwargs for the scikit-optimize optimizer (currently unused).
    nevergrad_opt : nevergrad.optimizers.base.ConfiguredOptimizer, optional
        Nevergrad optimizer class, by default Hammersley-seeded two-points DE.
    sbi_kwargs : dict, optional
        Extra kwargs for :class:`SBI_optimizer`.

    Returns
    -------
    snMOptimizer
        Optimizer instance for the requested backend.

    Raises
    ------
    ImportError
        If the requested backend's optional dependencies are not installed.
    """
    if backend == 'ng':
            return NG_optimizer(params_dict.copy(), batch_size, rounds, nevergrad_opt, nevergrad_kwargs=nevergrad_kwargs, parallel_jobs=parallel_jobs)  
    elif backend == 'skopt':
            return SKopt_optimizer(params_dict.copy(), batch_size, rounds, parallel_jobs=parallel_jobs)
    elif backend == 'sbi':
            if not sbi_loaded:
                raise ImportError("SBI backend requires sbi and torch. Install with: pip install sNMO[sbi]")
            return SBI_optimizer(params_dict.copy(), batch_size, rounds, parallel_jobs=parallel_jobs, **sbi_kwargs)
    elif backend == 'ax':
            if not ax_loaded:
                raise ImportError("Ax backend requires ax-platform. Install with: pip install sNMO[ax]")
            return Ax_optimizer(params_dict.copy(), batch_size, rounds, parallel_jobs=parallel_jobs)
            
class snMOptimizer():
    """Abstract base class defining the ask/tell optimizer contract.

    Subclasses must implement ``ask()`` (propose a batch of candidate
    parameter sets), ``tell(points, errors)`` (report their errors), and
    ``get_result()`` (return the best parameter set found).
    """
    def __init__():
        raise "Not Implemented; this is an abstract class"
        pass
    def ask():
        """Propose a batch of candidate parameter sets. Implemented by subclasses."""
        pass
    def tell():
        """Report errors for the last asked batch. Implemented by subclasses."""
        pass
    def get_result():
        """Return the best parameter set found. Implemented by subclasses."""
        pass
    def optimize(self, func, error_func=None, kwargs={}):
        """Run the full ask/tell loop against a user-supplied function.

        Parameters
        ----------
        func : callable
            Called with each candidate param dict; returns either the error
            directly or values consumable by ``error_func``.
        error_func : callable, optional
            Converts ``func``'s output to a scalar error. If None, ``func``
            must return the error itself.
        kwargs : dict, optional
            Unused.

        Returns
        -------
        dict
            Best-fit parameters from :meth:`get_result`.
        """
        #this is a wrapper function to allow the user to pass in a function to optimize, and an error function to use if the user wants to use a different error function
        #than the one defined in the model. If no error function is passed, the func most return a single value which will be used as the error
        #or args that can be passed to the error function
        def _inner_round(param_dict):
            if error_func is not None:
                return error_func(func(param_dict))
            else:
                return func(param_dict)
        for i in np.arange(self.rounds): 
            param_dict = self.ask()
            errors = Parallel(n_jobs=self.parallel_jobs, backend='multiprocessing')(delayed(_inner_round)(param_dict) for i in np.arange(self.batch_size))
            self.tell(param_dict, errors)
        return self.get_result()
        
    def attach_units(self, param_dict):
        """Attach Brian2 units to raw float parameter values.

        Parameters
        ----------
        param_dict : dict or list of dict
            Parameter values keyed by name, ordered like the constraint dict.

        Returns
        -------
        dict or list of dict
            Same structure with values converted to Brian2 Quantities.
        """
        if isinstance(param_dict, list):
            new_list = []
            for row in param_dict:
                for i, (key, val) in enumerate(row.items()):
                    row[key] = val * self._units[i]
                new_list.append(row)
            param_dict = new_list
        elif isinstance(param_dict, dict):
            for i, (key, val) in enumerate(param_dict.items()):
                param_dict[key] = val * self._units[i]
        return param_dict

class NG_optimizer(snMOptimizer):
    """Nevergrad-backed optimizer.

    Parameters
    ----------
    params_dict : dict
        ``{name: [low, high]}`` constraints plus a ``'units'`` key.
    batch_size : int
        Candidates per round.
    rounds : int
        Number of rounds (budget = rounds * batch_size).
    optimizer : nevergrad.optimizers.base.ConfiguredOptimizer
        Nevergrad optimizer class to instantiate.
    nevergrad_kwargs : dict, optional
        Extra kwargs forwarded to the Nevergrad optimizer.
    batch_trials : bool, optional
        Return asked params as a dict of lists (True) or list of dicts
        (False), by default True.
    include_units : bool, optional
        Attach Brian2 units to asked params, by default True.
    parallel_jobs : int, optional
        Parallel evaluation jobs used by :meth:`snMOptimizer.optimize`.
    """
    def __init__(self, params_dict, batch_size, rounds, optimizer, nevergrad_kwargs={}, batch_trials=True, include_units=True, parallel_jobs=1):
        #Build Params
        self._units = [resolve_unit(x) for x in params_dict.pop('units')]
        self._params = OrderedDict(params_dict)
        self._build_params_space()
        #intialize the optimizer
        self.rounds = rounds
        self.batch_size = batch_size
        self.optimizer = optimizer
        budget = (rounds * batch_size)
        self.batch_trials = batch_trials
        self.include_units = include_units
        self.opt = self.optimizer(parametrization=self.params, num_workers=batch_size, budget=budget, **nevergrad_kwargs)
    def _build_params_space(self):
        ## Params should be a dict
        var_dict = {}
        for key, var in self._params.items():
            temp_var = ng.p.Scalar(lower=var[0], upper=var[1], mutable_sigma=True) #Define them in the space that nevergrad wants
            var_dict[key] = temp_var
        self.params = ng.p.Dict(**var_dict)
    def ask(self, n_points=None):
        """Ask the backend for a batch of candidate parameter sets.

        Parameters
        ----------
        n_points : int, optional
            Number of candidates; defaults to ``batch_size``.

        Returns
        -------
        dict or list of dict
            Candidate parameters (dict of lists when ``batch_trials``),
            with Brian2 units attached when ``include_units``.
        """
        if n_points is None:
            n_points = self.batch_size
        self.points_list = []
        self.param_list =[]
        for p in np.arange(n_points):
                temp = self.opt.ask()
                self.param_list.append(temp.value)
                self.points_list.append(temp)
        param_list = pd.DataFrame(self.param_list)
        if self.batch_trials: 
            param_dict = param_list.to_dict('list')
        else:
            param_dict = param_list.to_dict('records')
        if self.include_units:
            param_dict = self.attach_units(param_dict)
        return param_dict
    def tell(self, points, errors):
        """Report per-candidate errors for the last asked batch.

        Parameters
        ----------
        points : Any
            Unused; the internally stored asked points are used.
        errors : numpy.ndarray
            Error per candidate, shape ``(n_points,)``.
        """
        #assume its coming back in with the same number of points
        #otherwise this will break
        assert errors.shape[0] == len(self.points_list)
        for i, row in enumerate(self.points_list):
            self.opt.tell(row, errors[i])
    def get_result(self, with_units=True):
        """Return the backend's recommended best parameter set.

        Parameters
        ----------
        with_units : bool, optional
            Attach Brian2 units, by default True.

        Returns
        -------
        dict
            Best-fit parameter values keyed by name.
        """
        best_val = self.opt.provide_recommendation().value
        if with_units:
            for i, (key, val) in enumerate(best_val.items()):
                best_val[key] = val * self._units[i]
        return best_val
        
class SKopt_optimizer(snMOptimizer):
    """scikit-optimize-backed optimizer.

    Parameters
    ----------
    params : list
        Parameter bounds as skopt dimension definitions.
    param_labels : list of str
        Parameter names matching ``params`` order.
    batch_size : int
        Candidates per round.
    rounds : int
        Number of rounds.
    optimizer : str, optional
        skopt base estimator (e.g. 'RF', 'GP'), by default 'RF'.
    parallel_jobs : int, optional
        Parallel evaluation jobs, by default 1.
    skopt_kwargs : dict, optional
        Unused.
    """
    def __init__(self, params, param_labels, batch_size, rounds, optimizer='RF', parallel_jobs=1, skopt_kwargs={}):
        #Build Params
        self._params = params
        self._param_labels = param_labels
        self._build_params_space()
        self.rounds = rounds
        self.batch_size = batch_size
        #intialize the optimizer
        self.opt = Optimizer(dimensions=self.params, base_estimator=optimizer, n_initial_points=self.batch_size*3, acq_optimizer='sampling', n_jobs=-1)

    def _build_params_space(self):
        self.params = space.Space(self._params)
    
    def ask(self, n_points=None):
        """Ask skopt for a batch of candidates.

        Parameters
        ----------
        n_points : int, optional
            Number of candidates; defaults to ``batch_size``.

        Returns
        -------
        dict
            Candidate values as ``{label: ndarray}`` (no units attached).
        """
        if n_points is None:
            n_points = self.batch_size
        self.param_list = np.asarray(self.opt.ask(n_points=n_points)) ##asks the optimizer for new params to fit
        self.param_dict = {}
        for col, label in zip(self.param_list.T, self._param_labels):
            self.param_dict[label] = col
        return self.param_dict
    def tell(self, points, errors):
        """Report per-candidate errors for the last asked batch.

        Parameters
        ----------
        points : Any
            Unused; the internally stored asked points are used.
        errors : numpy.ndarray
            Error per candidate, shape ``(n_points,)``.
        """
        #assume its coming back in with the same number of points
        #otherwise this will break
        assert errors.shape[0] == len(self.param_list)
        self.opt.tell(self.param_list.tolist(), errors.tolist())
    def get_result(self):
        """Return the best parameter set found so far.

        Returns
        -------
        dict
            Best-fit parameter values keyed by label.
        """
        results = self.opt.get_result() #returns a result containing the param - error matches
        out = results.x ##asks the optimizer for new params to fit
        param_dict = {}
        for label, value in zip(self._param_labels, out):
            param_dict[label] = value
        return param_dict

if not sbi_loaded:
    # Provide a stub so references don't break at import time
    SBI_optimizer = None
else:
  class SBI_optimizer(snMOptimizer):
    """Simulation-based-inference (NPE) 'optimizer'.

    Wraps sequential NPE in the ask/tell interface. ``ask`` samples from the
    current proposal: the prior, or a truncated prior (``RestrictedPrior``)
    around the latest posterior at ``x_obs``. ``tell`` trains on the returned
    feature vectors, and ``get_result`` gives the MAP (or highest log-prob
    sample) of the latest posterior.

    Proposals always wrap the *base* prior (TSNPE), so every round can use the
    first-round (maximum-likelihood) loss. A prefit amortized posterior
    (a ``PosteriorBundle``, ``*_bundle.pt``, ``*_post.pkl`` or a directory)
    replaces the prior as the first proposal, and with ``rounds=0`` it is the
    result.

    Parameters live in theta space internally (log10 for log-scaled
    parameters); ``ask`` and ``get_result`` always return physical Quantities.
    """
    def __init__(self, params_dict, batch_size, rounds, x_obs=None, n_initial_sim=1000, prefit_posterior=None,
                 sample_conditional=None, parallel_jobs=1, density_estimator='maf', z_score_x='independent',
                 log_scale=(), thresholder_quantile=1e-4, thresholder_samples=1_000_000, simulator=None,
                 output_dir='output', plot=True, training_kwargs=None, warm_start=True):
        """
        Args:
            params_dict (dict): ``{name: [low, high], ..., 'units': [...]}`` constraints.
            batch_size (int): simulations per round after the first.
            rounds (int): inference rounds run by :meth:`fit`.
            x_obs (array, optional): observation (feature vector) to focus on.
            n_initial_sim (int): simulations in the first round when there is no prefit posterior.
            prefit_posterior: bundle / path / posterior from ``sNMO.create_posterior``. Parameter names
                must match the constraints (raises ``ValueError``); differing bounds warn and the bundle wins.
            sample_conditional: not supported anymore (raises ``NotImplementedError``).
            density_estimator (str): sbi density estimator for the sequential rounds.
            z_score_x (str): z-scoring of x for the density estimator.
            log_scale: log-scaled parameter names, or "auto" (ignored with a bundle: its space wins).
            thresholder_quantile (float): density quantile that bounds the truncated proposals.
            thresholder_samples (int): samples used to estimate that quantile.
            simulator: callable ``theta_phys (n, d) -> x (n, F)`` (e.g. ``BrianFeatureSimulator``) used by
                :meth:`fit`; defaults to the bundle's simulator, else ``model.build_feature_curve``.
            output_dir (str): where :meth:`fit` writes its figures.
            plot (bool): write per-round figures in :meth:`fit`.
            training_kwargs (dict): extra kwargs for ``NPE.train``.
            warm_start (bool): with a prefit bundle and no custom ``simulator``, add the bundle's stored
                prior simulations (<= 1000) as round-0 training data, so the sequential estimator does not
                start from a single small round. Valid for truncated-prior NPE (same first-round loss).
        """
        if sample_conditional is not None:
            raise NotImplementedError("sample_conditional is no longer supported; fix parameters in the prior "
                                      "(create_posterior prior.fixed) instead")
        from ..sbi_tools.posterior import load_posterior_any

        block = dict(params_dict)
        self.param_space = ParamSpace.from_constraints(block, log_scale=log_scale)
        self.bundle = None
        self.prefit = False
        if prefit_posterior is not None:
            logging.debug('Loading prefit posterior from {}'.format(prefit_posterior))
            bundle = load_posterior_any(prefit_posterior, fallback_space=self.param_space)
            if bundle.names != self.param_space.names:
                raise ValueError(f"Prefit posterior parameters {bundle.names} do not match the constraint "
                                 f"parameters {self.param_space.names}")
            if not bundle.param_space.bounds_close(self.param_space):
                warnings.warn(f"Prefit posterior space {bundle.param_space} differs from the constraints "
                              f"{self.param_space}; using the posterior's", stacklevel=2)
            self.param_space = bundle.param_space
            self.bundle = bundle
            self.prefit = True
        self._params = OrderedDict((s.name, [s.low, s.high]) for s in self.param_space.specs)
        self._units = self.param_space.unit_objects()
        self.params = self.param_space.prior()  # BoxUniform over theta space: the base prior

        self.n_initial_sim = n_initial_sim
        self.rounds = rounds
        self.batch_size = batch_size
        self.parallel_jobs = parallel_jobs
        self.thresholder_quantile = thresholder_quantile
        self.thresholder_samples = int(thresholder_samples)
        self.simulator = simulator
        self.output_dir = output_dir
        self.plot = plot
        self.training_kwargs = dict(training_kwargs or {})
        self.optimizer = NPE
        self.opt = NPE(prior=self.params, density_estimator=posterior_nn(model=density_estimator, z_score_x=z_score_x),
                       show_progress_bars=False)
        self.posteriors = [self.bundle.posterior] if self.prefit else []
        self.warm_start_rows = 0
        if (warm_start and self.prefit and simulator is None and self.bundle.theta_sample is not None
                and self.bundle.x_sample is not None):
            th = torch.as_tensor(self.bundle.theta_sample, dtype=default_dtype)
            xs = torch.as_tensor(self.bundle.x_sample, dtype=default_dtype)
            self.opt.append_simulations(th, xs, exclude_invalid_x=True)  # prior draws: round 0
            self.warm_start_rows = int(len(th))
        self.proposal = self.params
        self.proposals = [self.params]
        self._rounds_trained = 0
        self.x_obs = None
        self._x_t = None
        self.theta_list = None
        self.param_list = None
        if x_obs is not None:
            self.set_x(x_obs)

    @property
    def posts(self):
        """Back-compat alias: posteriors so far (the prior if none yet)."""
        return self.posteriors if self.posteriors else [self.params]

    def set_x(self, x):
        """Set the observation (shape ``(features,)`` or ``(1, features)``).

        Validated with the bundle's ``check_x`` when there is a prefit posterior.
        """
        x = np.asarray(x.detach().cpu().numpy() if hasattr(x, 'detach') else x, dtype=float).reshape(-1)
        if self.bundle is not None:
            self.bundle.check_x(x)
        self.x_obs = x
        self._x_t = torch.as_tensor(x, dtype=default_dtype).reshape(1, -1)
        for p in self.posteriors:
            p.set_default_x(self._x_t)
        if self.prefit and self._rounds_trained == 0:
            self.proposal = self._restricted(self.posteriors[-1])
            self.proposals = [self.params, self.proposal]

    def _require_x(self):
        if self._x_t is None:
            raise ValueError("No observation set: pass x_obs or call set_x() first")

    def _density_thresholder(self, posterior):
        """Same rule as ``sbi.utils.get_density_thresholder`` (keep the 1 - quantile highest-density
        region), but quiet and on the unnormalized log-density: normalization only shifts log_prob by a
        constant, so the region is identical without the Monte Carlo leakage estimate on every call."""
        x_t = self._x_t
        n = self.thresholder_samples
        with torch.no_grad():
            samples = posterior.sample((n,), x=x_t, show_progress_bars=False)
            lp = posterior.log_prob(samples, x=x_t, norm_posterior=False)
        threshold = torch.sort(lp).values[int(self.thresholder_quantile * n)]

        def accept(theta):
            with torch.no_grad():
                return (posterior.log_prob(theta, x=x_t, norm_posterior=False) > threshold).bool()
        return accept

    def _restricted(self, posterior):
        """Truncated *base* prior around ``posterior`` at x_obs (never chains proposals)."""
        posterior.set_default_x(self._x_t)
        return RestrictedPrior(self.params, self._density_thresholder(posterior), posterior=posterior,
                               sample_with='sir')

    def _build_params_space(self):
        """Kept for back-compat: rebuild the BoxUniform prior from ``param_space``."""
        self.params = self.param_space.prior()

    def _sample_theta(self, n, proposal=None):
        proposal = self.proposal if proposal is None else proposal
        if isinstance(proposal, RestrictedPrior):
            return proposal.sample((int(n),), show_progress_bars=False, print_rejected_frac=False)
        return proposal.sample((int(n),))

    def ask(self, n_points=None):
        """Sample candidates from the current proposal.

        Returns:
            dict: ``{name: Quantity array of shape (n_points,)}`` in physical units. The physical
            values are also kept in ``self.param_list`` (n, d) and theta values in ``self.theta_list``.
        """
        if n_points is None:
            n_points = self.batch_size
        theta = self._sample_theta(n_points).to(default_dtype)
        self.theta_list = theta
        self.param_list = self.param_space.to_physical(theta)
        self.param_dict = self.param_space.to_quantities(self.param_list)
        return self.param_dict

    def tell(self, points, errors):
        """Train on the last asked batch and truncate the next proposal around the new posterior.

        Parameters
        ----------
        points : Any
            Unused; the internally stored asked points are used.
        errors : array (n_points, n_features)
            Feature vectors (sbi's x) of the asked candidates.
        """
        self._require_x()
        x = torch.as_tensor(np.asarray(errors, dtype=np.float32))
        if x.ndim == 1:
            x = x.reshape(-1, 1)
        assert x.shape[0] == len(self.theta_list), "tell() needs one row per asked point"
        self.opt.append_simulations(self.theta_list, x, proposal=self.proposal, exclude_invalid_x=True)
        kw = dict(force_first_round_loss=True, show_train_summary=False)
        kw.update(self.training_kwargs)
        dens_est = self.opt.train(**kw)
        posterior = self.opt.build_posterior(dens_est)
        posterior.set_default_x(self._x_t)
        self.posteriors.append(posterior)
        self._rounds_trained += 1
        self.proposal = self._restricted(posterior)
        self.proposals.append(self.proposal)

    def sample_posterior(self, n=1000, physical=True):
        """Samples from the latest posterior at x_obs (physical units unless ``physical=False``)."""
        self._require_x()
        if not self.posteriors:
            raise RuntimeError("No posterior yet: call tell() first or pass prefit_posterior")
        s = self.posteriors[-1].sample((int(n),), x=self._x_t, show_progress_bars=False)
        return self.param_space.to_physical(s) if physical else s

    def get_result(self, points=50, from_cache=False, use_map=True, map_kwargs=None):
        """Best parameter set of the latest posterior, as ``{name: Quantity}``.

        Parameters
        ----------
        points : int
            Posterior samples to score when ``use_map`` is False.
        from_cache : bool
            Score the last asked samples instead of new posterior samples.
        use_map : bool
            Return the posterior MAP (gradient ascent) instead of the best sample.
        map_kwargs : dict, optional
            Passed to ``DirectPosterior.map`` (e.g. ``num_iter``, ``num_init_samples``).
        """
        self._require_x()
        if not self.posteriors:
            raise RuntimeError("No posterior yet: call tell() first or pass prefit_posterior")
        post = self.posteriors[-1]
        post.set_default_x(self._x_t)
        if use_map:
            kw = dict(show_progress_bars=False)
            kw.update(map_kwargs or {})
            theta = post.map(**kw).reshape(-1)
        else:
            if from_cache and self.theta_list is not None:
                samples = self.theta_list
            else:
                samples = post.sample((int(points),), show_progress_bars=False)
            self.x_posterior_samples = samples
            with torch.no_grad():
                log_prob = post.log_prob(samples, norm_posterior=False)
            theta = samples[int(torch.argmax(log_prob))]
        phys = self.param_space.to_physical(theta.detach().cpu().numpy())
        return {name: phys[i] * u for i, (name, u) in enumerate(zip(self.param_space.names, self._units))}

    def _simulate(self, model, n):
        sim = self.simulator
        if sim is None and self.bundle is not None and self.bundle.protocol is not None and 'model' in self.bundle.meta:
            sim = self.simulator = self.bundle.simulator()
        if sim is not None:
            return sim.simulate(self.param_list) if hasattr(sim, 'simulate') else np.asarray(sim(self.param_list))
        model.set_params({'N': n})
        return model.build_feature_curve(self.param_dict)

    def fit(self, model, id='default'):
        """Run ``rounds`` of sequential inference; returns :meth:`get_result`.

        Simulates with ``self.simulator`` (default: the prefit bundle's), or
        ``model.build_feature_curve`` when neither is available.
        """
        self._require_x()
        if self.plot:
            os.makedirs(self.output_dir, exist_ok=True)
        print(f"== Starting Optimizer with {self.rounds} rounds ===")
        for i in np.arange(self.rounds):
            print(f"[CELL {id}] - iter {i} start")
            t_start = time.time()
            n = self.n_initial_sim if (i == 0 and not self.prefit) else self.batch_size
            self.ask(n_points=n)
            y = self._simulate(model, n)
            print(f"sim {(time.time()-t_start)/60} min end")
            self.tell(self.param_dict, y)
            res = self.get_result(use_map=False, points=500)
            if self.plot and model is not None and getattr(model, 'realX', None) is not None:
                try:
                    plot_trace(res, model)
                    plt.savefig(os.path.join(self.output_dir, f"{id}_{i}_fit_vm.png"))
                    plot_IF(res, model)
                    plt.savefig(os.path.join(self.output_dir, f"{id}_{i}_fit_IF.png"))
                    plot_feature_curve(self.x_obs, model, res)
                    plt.savefig(os.path.join(self.output_dir, f"{id}_{i}_feature_curve.png"))
                except Exception as exc:  # plots must not stop a fit
                    logging.warning("Plotting failed in round %s: %s", i, exc)
            valid = np.isfinite(np.asarray(y, dtype=float)).all(axis=1)
            print(f"[CELL {id}] - iter {i} excuted in {(time.time()-t_start)/60} min "
                  f"({valid.mean():.0%} valid simulations)")
        return self.get_result()

    def fi_passthru(self, args):
            """Simulator passthrough for SBI: torch params in, FI-curve features out.

            Parameters
            ----------
            args : torch.Tensor
                Candidate parameters, shape ``(n_candidates, n_params)``.

            Returns
            -------
            torch.Tensor
                FI-curve feature matrix, NaN/Inf replaced with 0.
            """
            dict_in = {}
            for i, (row, (key, val)) in enumerate(zip(args.numpy().T, self._params.items())):
                dict_in[key] = row * self._units[i]
            self.model.set_params({'N': args.numpy().shape[0]})
            out = np.nan_to_num(np.hstack((self.model.build_FI_curve(dict_in))).reshape(args.numpy().shape[0], -1), posinf=0, neginf=0)
            return torch.tensor(out, dtype=default_dtype)

if ax_loaded:
    class Ax_optimizer():
        """Ax (Bayesian optimization) backed optimizer.

        Uses a Sobol-then-GPEI generation strategy. Only available when the
        ``ax`` extra is installed (``pip install sNMO[ax]``).

        Parameters
        ----------
        params_dict : dict
            ``{name: [low, high]}`` constraints plus a ``'units'`` key.
        batch_size : int
            Candidates per round.
        rounds : int
            Number of rounds.
        device_gp : {'cuda', 'cpu'}, optional
            Device for the GP model (falls back to cpu), by default 'cuda'.
        num_sobol : int, optional
            Number of Sobol (quasi-random) rounds before GPEI, by default 3.
        parallel_jobs : int, optional
            Unused, by default 1.
        """
        class dummy_metric(Metric):
            def fetch_trial_data(self, trial):  
                records = []
                for i, (arm_name, arm) in enumerate(trial.arms_by_name.items()):
                    params = arm.parameters
                    records.append({
                        "arm_name": arm_name,
                        "metric_name": self.name,
                        "mean": trial.run_metadata['snm_error'][i],
                        "sem": 0.0,
                        "trial_index": trial.index,
                    })
                return Data(df=pd.DataFrame.from_records(records))

        class dummy_runner(Runner):
                def __init__(self, parent_obj):
                    self.parent_obj = parent_obj
                def run(self, trial):
                    return {"name": str(trial.index), "snm_error": self.parent_obj._error}

        def __init__(self, params_dict, batch_size, rounds, device_gp='cuda', num_sobol=3,parallel_jobs=1):

            self._units = [resolve_unit(x) for x in params_dict.pop('units')]
            self._params = OrderedDict(params_dict)
            self._build_params_space()
            self.rounds = rounds
            self.batch_size = batch_size
            if device_gp=='cuda':
                self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            else:
                self.device = torch.device("cpu")
            self.num_sobol = num_sobol
            self.gs = self._build_gs()
            self.opt = AxClient(enforce_sequential_optimization=False, generation_strategy=self.gs)
            self.exp = Experiment(name='snm_fitting', search_space=SearchSpace(parameters=self.params))
            #self.opt.create_experiment(parameters=self.params, choose_generation_strategy_kwargs={"max_parallelism_override": batch_size}, objective_name='snm_fit')
            self.metric = Ax_optimizer.dummy_metric(name="booth")
            optimization_config = OptimizationConfig(
                    objective = Objective(
                        metric=self.metric, 
                        minimize=True,
                    ),
                    )
            self.exp.runner = Ax_optimizer.dummy_runner(parent_obj=self)
            self.exp.optimization_config = optimization_config
            self.model = Models.SOBOL
            self._internal_run_count = int(-1)

        def _build_params_space(self):
            self.params = []
            for key, val in self._params.items():
                self.params.append(RangeParameter(name=key, lower=float(val[0]), upper=float(val[1]), parameter_type=ParameterType.FLOAT))

        def _build_gs(self):
            
            gs = GenerationStrategy(
                steps=[
                    # I omit a few settings when copying from the auto-selected generation strategy above, since those
                    # settings are just the defaults, but you can include them too if you'd like. Refer to the docs on
                    # `GenerationStep` for meanings of these settings: 
                    # https://ax.dev/api/modelbridge.html#ax.modelbridge.generation_strategy.GenerationStep
                    GenerationStep(
                        model=Models.SOBOL, 
                        num_trials=self.batch_size*self.num_sobol, 
                        min_trials_observed=self.batch_size*self.num_sobol, 
                        model_kwargs={'deduplicate': True, 'seed': None}, 
                        # Any kwargs you want passed to `modelbridge.gen`
                    ),
                    GenerationStep(
                        model=Models.GPEI,
                        num_trials=-1,
                        max_parallelism=self.batch_size,  # Can set higher parallelism if needed
                        model_kwargs = {"torch_dtype": torch.float, "torch_device": self.device},
                    )
                ]
            )
            return gs
        
        def ask(self, n_points=None):
            """Ask Ax's generation strategy for a batch of candidates.

            Parameters
            ----------
            n_points : int, optional
                Number of candidates; defaults to ``batch_size``.

            Returns
            -------
            dict
                Candidate values as ``{name: list}`` with Brian2 units.
            """
            if n_points is None:
                n_points = self.batch_size
            self._internal_run_count +=1
            self.points_list = []
            self.param_list =[]
            self.points_list = self.gs.gen(experiment=self.exp, n=n_points)
            for a in self.points_list.arms:
                self.param_list.append(a.parameters)
            param_list = pd.DataFrame(self.param_list)
                
            param_dict = param_list.to_dict('list')
            for i, (key, val) in enumerate(param_dict.items()):
                param_dict[key] = val * self._units[i]
            self.exp.new_batch_trial(generator_run=self.points_list)
            return param_dict
    
        def tell(self, points, errors):
            """Report per-candidate errors for the last asked batch.

            Parameters
            ----------
            points : Any
                Unused; the internally stored trial is used.
            errors : numpy.ndarray
                Error per candidate, shape ``(n_points,)``.
            """
            #assume its coming back in with the same number of points
            #otherwise this will break
            #assert errors.shape[0] == len(self.points_list)
            self._error = errors
            self.exp.trials[self._internal_run_count].run().mark_completed()
            data = self.exp.fetch_data()
            
        def get_result(self, with_units=True):
            """Return the best parameter set found across all trials.

            Parameters
            ----------
            with_units : bool, optional
                Attach Brian2 units, by default True.

            Returns
            -------
            dict
                Best-fit parameter values keyed by name.
            """
            best_parameters = self.find_best_parameters()
            best_val={}
            if with_units:
                for i, (key, val) in enumerate(best_parameters.items()):
                    best_val[key] = val * self._units[i]
            return best_val

        def find_best_parameters(self):
            """Return the arm parameters with the lowest observed error.

            Returns
            -------
            dict
                Raw (unitless) parameter values of the best arm.
            """
            data = self.exp.fetch_data().df
            # get the error
            error = data['mean'].to_numpy()
            min_idx = np.argmin(error)
            #get the trial and arm name of min
            arm_name = data['arm_name'].to_numpy()[min_idx]
            trial_index = data['trial_index'].to_numpy()[min_idx]
            #get those params
            param_dict = self.exp.arms_by_name[arm_name].parameters
            return param_dict


def plot_feature_curve(x_o, model, res):
    model.set_params({"N": 1})
    x_best = model.build_feature_curve(res)
    plt.clf()
    plt.plot(x_o)
    plt.plot(np.ravel(x_best))














