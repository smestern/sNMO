# sNMO : single neuron model optimzier (SNMO) (and network fitting)

This project features several methods for fitting single neuron traces recorded during whole-cell patch clamp recordings. The primary focus is fitting square pulse sweeping stimulation recordings. This project is focused/built for the neuronex-wm research group  

The actual package wraps several optimizers:  
-Nevergrad  
-SBI [https://www.mackelab.org/sbi/](https://www.mackelab.org/sbi/)  
-Ax (deprecated)
-Scikit-optimize (deprecated)

both sbi and nevergrad are recommended for models with wide / large parameter spaces.

## how-to
### basic fitting method (from command line)

The project contains several methods for fitting single neurons, from high level methods to low level custom fitting methods. The goal of this project is to have functional programming interface, as well as an object oriented interface for better constraints.

for neuronex-wm IRG2 members, there are two scripts to be used from the command line. These scripts are designed to fit single cells while handling most of the backend fitting procedures as well as data cleanup / QC.

#### -batch_SNM_fitter.py : A command line script used to iterate over a folder and fit the NWB's within. Allows parallelization, e.g. fitting one cell per thread. Call be called using the following commands
```
--inputFolder : a path to the folder containing the NWBS to be fitt
--outputFolder : a path to the output folder where fitting results will be saved, and progress will be reported
--optimizer : the optimizer to be used. Can be one of ['ng', 'skopt', 'sbi', 'snpe', 'ax']
--parallel : number of cells to fit simultaneously. Numbers below 1 mean one cell fit per thread.
--optimizerSettings : points to a json file that contains additional settings (see below)
```

--snm_fit.py : //TODO DOCS


### adjusting optimizer settings

In addition to the main settings, additional optimizer settings such as variable constraints, model choice, protocols to be used can be adjusted by editings the optimizer_settings.json or creating your own optimizer settings json and passing it as an arg. At a minimum this file needs to specifiy model choice and constraints.
```
{  "model_choice" : "adEx", //the model to be fit, found in models.py
   "stim_names_inc" : ["1000", "long"], // anything contained in these strings can be 
   "stim_names_exc" : ["rheo", "Rf50"],
   "sweeps_to_fit" : [],  //numeric sweeps to fit
   "constraints": { "adEx": { //the constraints for the variables found in the model.
                        "C" : [5, 350], //constraints should be [low, high] pairs
                        "taum": [9, 250],
                        "EL": [-90, -50],
                        "VT": [-70, -20],
                        "tauw" : [1, 500],
                        "a" : [-2, 5], 
                        "b" : [0.001, 100],
                        "VR" : [-80, -30],
                        "DeltaT": [0.5, 5],
                        "units" : ["pF", "ms", "mV", "mV", "ms", "nS", "pA", "mV", "mV"] //Units for the constraints, in order of how they are listed above
                        }                    
}
}

```

### adding custom models to fit

Adding custom models is fairly easy. Custom models can be added currently by modifying models.py found in the b2_model subfolder. The model needs to be specified in the standard format required by brian2.
```
asqEx = dict(eqs=Equations('''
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
        '''), threshold='v>Vcut', reset='v=VR; w+=b; vc+=bVT', refractory='refrac', method='euler', init_var=dict(vc='VT', v='EL')) 
```
eqs: specifies the ODE of the neuronal model
threshold: triggers the reset (keyword) code
refractory: is the refractory period after a spike where the model cannot fire.  
method: the method of integration. (optional)
init_var: a dictionary of intialized variables.


### Building an amortized posterior

`sNMO.create_posterior` simulates a model over a wide prior on a fixed stimulus protocol, trains a neural posterior estimator (NPE, via [sbi](https://sbi-dev.github.io/sbi/)), and saves a reusable bundle. With the bundle you can get a posterior over parameters for any recording, or use it as the starting point (`prefit_posterior`) of the SBI optimizer. It needs the `sbi` extra (Python >= 3.10): `pip install -e ".[sbi]"`.

```
# check a model's constraints against its equations, then simulate 16 prior draws
snmo-posterior validate --model cadEx

# simulate 100k draws in 8 worker processes, train, run diagnostics
snmo-posterior build --model adEx --tag adex_wide --out posteriors --n-sims 100000 --workers 8

# posterior for one recording (MAP, median and 5-95% range per parameter)
snmo-posterior infer --bundle posteriors/adex_wide_bundle.pt --file cell.nwb

# show the full config with overrides applied
snmo-posterior print-config --set 'stimulus.amplitudes=[-90,-50,50,90]'
```
`snmo-posterior` is the same as `python -m sNMO.create_posterior`. Any config value can be changed with `--set section.key=value`. Values are parsed as JSON, and unknown keys are an error.

From Python:
```python
from sNMO.create_posterior import build_posterior
from sNMO.sbi_tools.posterior import load_bundle

bundle = build_posterior(model="adEx", tag="adex_wide", overrides=["simulation.n_sims=20000"])
bundle = load_bundle("posteriors/adex_wide_bundle.pt")    # later, or on another machine
x_o = bundle.observe_file("cell.nwb")                     # same protocol and feature code as the training sims
samples = bundle.sample(x_o, n=1000)                      # physical units; columns are bundle.names
best = bundle.map(x_o)
```

**What goes into the posterior** is set in `sNMO/posterior_config.json` (pass your own with `--config`; it is merged onto the defaults):
- **`prior`**: by default the constraints come from `optimizer_settings.json` for the chosen model. Custom models need an inline block (`{"p": [lo, hi], ..., "units": [...]}`). With `log_scale: "auto"`, parameters with `low > 0` and `high/low >= 50` are sampled on a log10 axis. `fixed` holds parameters constant (`{"EL": [-70, "mV"]}`).
- **`stimulus`**: a synthetic step protocol (default: -70, -50, 50, 70 pA steps, 1 s long), or `"type": "file"` to copy the steps from a reference NWB/ABF. The protocol fixes the sweeps and their order. A recording is matched to it by step amplitude and aligned on the step onset, so its own sweep order, test pulse and timing don't matter.
- **`features`**: `standard` gives the rate and mean ISI per sweep, the RMP, and the steady-state and minimum V of the negative sweeps, all in windows relative to the step. `legacy` reproduces the old `build_feature_curve` layout. You can register your own set with `sNMO.sbi_tools.features.register_feature_set` and select it with `features.module`.
- **`simulation`**: simulations are written in chunks to `<output_dir>/sims/`. Re-running the same command resumes and skips finished chunks; changing the prior, protocol, model or features refuses to resume.

**Outputs** in `output_dir`: `<tag>_bundle.pt` (loads with `torch.load(weights_only=True)` and doesn't depend on pickled sbi objects), a readable `<tag>_bundle.json`, `<tag>_pairplot.png` (a held-out simulation with its true parameters marked), `<tag>_sbc.png` (simulation-based calibration), and `sims/`. The bundle metadata records the fraction of invalid simulations; if it's above about 50%, narrow the prior.

**Using it in a fit**: set `"sbi": {"prefit_posterior": "posteriors/adex_wide_bundle.pt", "rounds": 0}` in `optimizer_settings.json`, or pass `prefit_posterior=` to `snm_fit.run_optimizer(..., optimizer="sbi")`. With `rounds: 0` the amortized posterior is used as-is. With more rounds it seeds sequential (truncated-prior) NPE focused on the cell. The parameter names in the constraints must match the bundle's.

Older `*_post.pkl` posteriors from sbi 0.21 don't load on current sbi. Rebuild them from the saved simulations with `snmo-posterior build --from-sims path/to/TAG --set features.name=legacy` (this reads `TAG_theta_ds.npy` / `TAG_res_ds.npy`). The prior (`prior.constraints`, with `log_scale: []`) and the stimulus must match the ones those simulations used, because only the feature count can be checked. Simulations made with the old adIF block (gL = 0) are better regenerated.

### Choosing an optimizer


