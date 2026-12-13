# Environments

The project separates GPAW simulations from analysis and quantum machine learning.

| Task | Environment |
| --- | --- |
| Datasets, saved-data analysis and figures | Python 3.10+ with `requirements.txt` |
| Site-memory QSVMs and IBM workflows | [modeling.yaml](modeling.yaml), or [requirements-modeling.txt](requirements-modeling.txt) |
| GPAW simulations and the simulation notebook | [simulation.yaml](simulation.yaml), with Python 3.10, GPAW 25.7 and Open MPI |
| Tests | [requirements-dev.txt](requirements-dev.txt); install the modeling profile to exercise the real Qiskit backend |

For analysis from a virtual environment:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m scripts.workflows.run_analysis --help
```

Install `nbconvert nbclient ipykernel` in the same environment if running notebooks. For pip installations, use `python -m scripts.workflows.<stage>`. The shell launchers use conda, mamba or micromamba.

## Conda profiles

```bash
./scripts/environment/setup_environment.sh simulation
./scripts/environment/setup_environment.sh modeling
./scripts/environment/check_environment.sh simulation --mpi
```

The launcher defaults are `qml-zno-simulation` and `qml-zno-modeling`. Select an existing Conda environment by name or prefix:

| Variable | Used for |
| --- | --- |
| `QML_ZNO_SIM_ENV` | Simulations and the simulation notebook |
| `QML_ZNO_ANALYSIS_ENV` | Analysis and the analysis notebook |
| `QML_ZNO_MODEL_ENV` | Datasets, models and the models notebook |
| `QML_ZNO_CONDA` | Select the installed package manager |

The environment checker also accepts `--python PATH` for an existing interpreter. `--mpi` checks a two-process GPAW run and the simulation profile looks up the PAW datasets. Use the Open MPI bundled with that profile.

The simulation setup uses x86-64 packages and Rosetta on Apple Silicon. Use WSL2 for the shell launchers on Windows. See [simulation settings and resume rules](../docs/simulations.md) and [notebook execution](../notebooks/README.md).
