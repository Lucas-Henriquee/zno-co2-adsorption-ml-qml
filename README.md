# CO₂ adsorption on ZnO and site memory

This project studies how long the initial CO₂ adsorption site on ZnO (10-10) remains identifiable during molecular dynamics. Classical support vector machines and quantum-kernel SVMs classify the starting site from trajectory geometry. Selected quantum kernels were also measured on IBM Quantum hardware.

## Quick start

Use Python 3.10 or newer to analyze the saved data. GPAW is only needed to rerun the simulations.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt

python -m scripts.workflows.run_status zno_ic_final
python -m scripts.workflows.run_analysis paper \
  --scientific-results results/simulations/zno_ic_final \
  --run-id zno_paper_reproduction
```

Choose a new run ID to repeat the analysis. The paper workflow writes its figures and tables to `results/analyses/zno_paper_reproduction/paper/`. The AIMD post-processor also refreshes the per-frame descriptor CSVs in the selected simulation run.

## Study outputs

- [Site-memory curves, features and kernels](results/analyses/site_memory/) for the 100 K and 300 K simulations.
- [IBM results at 100 K](results/analyses/site_memory/ibm_summary_100k/ibm_summary.csv) and [300 K](results/analyses/site_memory/ibm_summary_300k/ibm_summary.csv), covering 25 hardware evaluations.
- [Site-memory figures and tables](results/analyses/site_memory/paper/) and [atomistic figures](results/analyses/zno_ic_final_paper_v2/paper/).

The saved runs include the inputs used for analysis. GPAW checkpoints and verbose calculator logs are omitted. Superseded runs are available in Git history.

## Workflows and notebooks

| Task | Entry point |
| --- | --- |
| Rerun DFT, TDDFT, CO₂ reduction, AIMD or NEB | [Simulation setup and commands](docs/simulations.md) |
| Rebuild datasets | [Dataset workflow](docs/datasets.md) |
| Run site-memory models or replay saved IBM kernels | [Site-memory and IBM workflows](docs/analysis.md#site-memory-time-resolved-site-identification) |
| Run the same Python modules in Jupyter | [Notebooks](notebooks/README.md) |
| Configure GPAW/MPI or Qiskit | [Environments](environments/README.md) |

> [!NOTE]
> IBM submission is opt-in and uses QPU time. Replay the published kernels to test the hardware analysis without an IBM account.

## Tests

```bash
python -m pip install -r environments/requirements-dev.txt
python -m pytest tests -q
```

See the [documentation index](docs/README.md) for the grouped model workflow, figure generation and the repository layout.
