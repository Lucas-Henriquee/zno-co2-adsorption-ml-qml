# CO₂ adsorption on ZnO and site memory

Code, data and results for the study *Exploring CO₂ Adsorption Sites on ZnO: From Atomistic Simulations to Classical and Quantum Machine Learning*.

![Relaxed top-metal, top-oxygen and bridge configurations of CO₂ on ZnO(10-10)](results/analyses/zno_ic_final_paper_v2/paper/fig01_adsorption_structures_contact.png)

The study asks whether three starting configurations of CO₂ on ZnO(10-10), top metal, top oxygen and bridge, are physically distinct, and how long the starting configuration remains identifiable at finite temperature.

- **Atomistic simulations.** DFT with and without the D3(BJ) dispersion correction, TDDFT, CO₂ reduction free energies, NEB, and AIMD at 100 and 300 K (six seeds per site).
- **Site memory.** In consecutive 40 fs windows of the AIMD, classifiers recover the starting configuration from the CO₂–surface geometry. The site memory is the time over which this stays significantly above random guessing (leave-one-seed-out validation, within-seed permutation tests).
- **Classical and quantum kernels.** An RBF SVM is compared with quantum-kernel SVMs (ZZ feature map) in ideal simulation and on the IBM Quantum `ibm_marrakesh` processor.

## Main results

- The three configurations are nearly linear and physisorbed. The adsorption energy spread is below 0.07 eV with PBE and below 0.05 eV with PBE-D3(BJ). The dispersion correction strengthens adsorption by 0.12–0.22 eV. No migration barrier was resolved along the NEB paths examined.
- The classical SVM recovers the starting configuration above random guessing through 320 fs at 300 K, during equilibration, and for at least 1 ps at 100 K.
- The standard quantum-kernel SVM loses site information earlier. Widening its kernel or changing the entanglement extends site memory.
- In 25 hardware runs, the hardware and ideal quantum-kernel SVMs differ by at most two correct classifications out of 18 trajectories. The results show no quantum advantage for this task.

## Quick start

Python 3.10 or newer is enough to analyze the saved data. GPAW is only needed to rerun the simulations.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt

python -m scripts.workflows.run_status zno_ic_final
python -m scripts.workflows.run_analysis paper \
  --scientific-results results/simulations/zno_ic_final \
  --run-id zno_paper_reproduction
```

`zno_ic_final` is the reference simulation run. Use a new run ID for each analysis. The command above writes figures and tables to `results/analyses/zno_paper_reproduction/paper/` and refreshes the per-frame AIMD descriptor CSVs in the selected simulation run.

## Saved results

| Output | Location |
| --- | --- |
| Simulation runs (DFT, TDDFT, CO₂ reduction, NEB, AIMD) | [results/simulations/](results/simulations/README.md) |
| Site-memory features, predictions and per-window statistics | [results/analyses/site_memory/](results/analyses/site_memory/) |
| IBM hardware results at 100 K and 300 K | [100 K](results/analyses/site_memory/ibm_summary_100k/ibm_summary.csv), [300 K](results/analyses/site_memory/ibm_summary_300k/ibm_summary.csv) |
| Manuscript figures and tables | [site memory](results/analyses/site_memory/paper/), [atomistic](results/analyses/zno_ic_final_paper_v2/paper/) |

GPAW checkpoints and verbose calculator logs are not stored. Superseded runs are available in the Git history.

## Repository layout

| Path | Content |
| --- | --- |
| `bin/` | Shell launchers for each stage (`run_simulations.sh`, `run_analysis.sh`, `run_datasets.sh`, `run_models.sh`, `run_all.sh`) |
| `scripts/` | Python modules behind the launchers |
| `configs/` | YAML configurations of each stage |
| `environments/` | Conda environments and the extra pip requirements |
| `notebooks/` | Notebooks that call the same modules |
| `data/`, `results/` | Starting geometries, datasets and saved runs |
| `docs/` | Documentation of each workflow |
| `tests/` | Test suite |

| Task | Documentation |
| --- | --- |
| Rerun DFT, TDDFT, CO₂ reduction, AIMD or NEB | [Simulations](docs/simulations.md) |
| Run site-memory models or replay saved IBM kernels | [Site-memory and IBM workflows](docs/analysis.md#site-memory-time-resolved-site-identification) |
| Rebuild datasets | [Datasets](docs/datasets.md) |
| Run the modules in Jupyter | [Notebooks](notebooks/README.md) |
| Configure GPAW/MPI or Qiskit | [Environments](environments/README.md) |

> [!NOTE]
> IBM submission is opt-in and uses QPU time. Replay the saved kernels to test the hardware analysis without an IBM account.

## Tests

```bash
python -m pip install -r environments/requirements-dev.txt
python -m pytest tests -q
```

## Citation

The manuscript is in preparation. Until it is published, cite this repository.
