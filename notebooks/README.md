# Notebooks

The notebooks call the same Python modules as the command line. Open them from the repository root or from `notebooks/`.

| Notebook | Use | Environment |
| --- | --- | --- |
| [zno-co2-simulations.ipynb](zno-co2-simulations.ipynb) | Build geometries and run the GPAW simulations | Simulation |
| [zno-co2-analysis.ipynb](zno-co2-analysis.ipynb) | Inspect saved runs and rebuild the figures and tables | Analysis |
| [zno-co2-models.ipynb](zno-co2-models.ipynb) | Compute site memory, plan IBM jobs, or replay saved kernels | Modeling |

Install the [appropriate environment](../environments/README.md). For a pip-based notebook environment, also install `nbconvert`, `nbclient` and `ipykernel`.

## Run from Python

Enable the `RUN_*` flags for the sections you want, then run from the repository root with the chosen environment active:

```bash
python -m nbconvert --to notebook --execute notebooks/zno-co2-analysis.ipynb \
  --output zno-co2-analysis.executed.ipynb
```

All `RUN_*` flags are off in the saved notebooks. In a fresh checkout, turn on an analysis or simulation section to generate its outputs. Use a new output ID for each analysis. The simulation notebook resumes an existing run from its saved YAML configuration.

For a Conda environment, the [notebook launcher](run_zno_notebook.sh) selects the relevant environment automatically. Run it from `notebooks/`, with the notebook filename and an optional output filename. Set `NB_TIMEOUT` to limit the time per cell.

In the models notebook, `RUN_IBM_PLAN` runs locally. `RUN_IBM_REUSE` reproduces the analysis with the saved kernels for the same windows and settings. `RUN_IBM_SUBMIT` sends new circuits to IBM and uses QPU time.
