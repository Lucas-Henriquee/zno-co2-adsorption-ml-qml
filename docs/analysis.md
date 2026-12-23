# Analysis

`bin/run_analysis.sh` builds tables and figures from one simulation run (and, for `models`,
one model run) into a new directory `results/analyses/<run-id>/`. One configuration,
`configs/analysis/zno_current.yaml`, is the default for every method
([keys](../configs/analysis/README.md)).

```bash
RUN=results/simulations/<run-id>
bin/run_analysis.sh paper --scientific-results $RUN --dry-run
bin/run_analysis.sh paper --scientific-results $RUN --run-id zno_paper_01
bin/run_analysis.sh science --scientific-results $RUN --run-id zno_science_01
bin/run_analysis.sh models --model-run results/models/<run-id> --run-id zno_models_analysis_01
```

`python -m scripts.workflows.run_analysis` takes the same arguments in an environment
that already has the analysis packages. `bin/run_analysis.sh --help` works without conda.

## Aliases

| Alias | Methods |
| --- | --- |
| `paper` | `co2rr_corrections`, `neb`, `md_trajectory`, `structures`, `paper_figures`, `paper_tables`, then the paper collection |
| `science` | `screening`, `co2rr_corrections`, `co2_reduction` (tables only) |
| `models`, `model-analysis` | `model_analysis` |
| `all` | every method |

Dependencies are added automatically. `paper_tables` needs `co2rr_corrections`, `neb`
and `md_trajectory`; `paper_figures` needs only those its figures read (fig05:
`co2rr_corrections`, fig06: `md_trajectory`, fig07: `neb`).

## Methods

A = `results/analyses/<run-id>/`; RUN = the simulation run.

| Method | Writes into A | Needs (in RUN unless noted) |
| --- | --- | --- |
| `screening` | `science/screening/ranked_candidates.csv` (descriptor ranking; no dataset reads it) | `dft_summary.csv`, `tddft_summary.csv` |
| `co2rr_corrections` | `science/co2rr/`: `co2rr_corrected_summary.csv` (variants a-c), note, diagnostic pathway plot and table | `co2rr_pathway_summary.csv`, `pathways/**/energy.json` |
| `co2_reduction` | `science/co2_reduction/` (merged DFT/TDDFT/CO₂RR tables) | `dft_summary.csv`, `tddft_summary.csv`, `co2rr_pathway_summary.csv`; `co2rr_corrections` |
| `neb` | `science/neb/`: `neb_image_energies.csv`, `neb_barriers.csv` (read by the paper); diagnostic plots and tables of `plot_neb` | `neb/<material>/*/neb_run_summary.json` (+ `neb_final_images.traj`) |
| `md_trajectory` | `science/md/`: `md_trajectory_analysis_summary.csv`, `md_desorption_sensitivity.csv`, diagnostic `md_nearest_site_occupancy.png` | `md/<material>/*/seed_*/md_*.traj` |
| `structures` | `science/structures/pymol/` (fig01, `export_pymol`) and the diagnostic preview `science/structures/zno_adsorption_sites_combined.png` | `dft_summary.csv`, the three `dft/<material>/<site>/<material>_<site>_optimized.xyz`, `metadata.json` and `clean_slab.traj` of `data/geometries/<material>/` (the run's, else the repository's) |
| `paper_figures` | `paper/`: fig03-fig07 (`.png`, `.pdf`, `_data.csv`) | `dft_summary.csv`; for fig04 also `tddft_summary.csv` and `tddft/<material>/*/transitions.csv` |
| `paper_tables` | `paper/table02_site_summary.{csv,md,tex}` | `dft_summary.csv` (`tddft_summary.csv` optional) |
| `model_analysis` | `models/tables/`, `models/figures/` | exactly one `benchmark_summary.csv`, and `confusion_matrix.csv` files, below the model run |

Missing optional inputs make the producers skip a figure or leave a table column `n/a`
(`[skip]` in the log); a skipped figure is listed in the registry with an empty sha256.

## Paper collection

Runs after the methods whenever `paper_figures` or `paper_tables` ran:

- A/`science/structures/pymol/` is copied to A/`paper/fig01_pymol/`, and the two fig01
  PNGs (`fig01_adsorption_structures.png`, `fig01_adsorption_structures_contact.png`)
  to A/`paper/`. A rendered fig01 without both PNGs fails the collection.
- A/`paper/figure_registry.csv` has one row per file (`item`, `file`,
  `producer_module`, `inputs`, `sha256`, `note`).
- Geometry warnings of the structures preview (C more than 1.5 Å from its site, slab
  atoms closer than 1.0 Å) fail `structures` and stop the run, unless
  `methods.structures.allow_geometry_warnings` is true; fig01 is then noted as a
  diagnostic draft.

Items, producers and caveats: [figures](figures.md). Partial MD (seeds still running)
is accepted; figures and tables report the trajectories present.

## Options

| Option | Effect |
| --- | --- |
| `--scientific-results DIR` | Simulation run (default `input.scientific_results`) |
| `--model-run DIR` | Model run (default `input.model_run`) |
| `--config PATH` | Another YAML with the same schema |
| `--run-id NAME` | Run directory name; default next `analysis_NN`; never reused |
| `--dry-run` | Validate inputs and print the commands and copies |
| `--list-methods` | Print methods and aliases |

## Records

- Each analysis run holds `config.yaml`, `logs/` and `run_manifest.json`: Git commit and
  dirty flag, environment, versions, sha256 of the simulation run's `run_manifest.json`
  and of every input, per-method commands and output hashes, and the paper registry.
  Paths in the manifest and registry are relative to the project root (absolute when
  outside it); `commands` keep the absolute argv that ran.
- Simulation and model runs are read only, except that `md_trajectory` writes
  `md/<material>/<site>/md_frame_analysis.csv` into RUN (the dataset builder reads it
  there; hashed in the manifest under `run_outputs`).
- `notebooks/zno-co2-analysis.ipynb` runs the same `run_analysis` commands.

Model figures are descriptive. The single-split, few-trajectory comparison is not
evidence of quantum advantage or of generalization to unseen materials or trajectories.

## Site memory (time-resolved site identification)

`scripts/analysis/site_memory.py` asks, window by window from the start of the AIMD,
whether the starting site can still be predicted from the CO₂ geometry. It is not a
`run_analysis` method; run it in the modeling environment (scikit-learn, and Qiskit for
the QSVM). The same steps, and the IBM comparison below, are in
`notebooks/zno-co2-models.ipynb`.

1. Frame analysis of every simulation run (writes `md/<material>/<site>/md_frame_analysis.csv`
   into the run; `zno_ic_final` already has it):

   ```bash
   python -m scripts.analysis.md_trajectory_analysis --results-dir results/simulations/zno_md_100k \
     --material ZnO --output-dir results/analyses/site_memory/traj_100k
   ```

2. Memory curve. Runs are combined only with the same temperature, time step, log
   interval and equilibration, and distinct seeds:

   ```bash
   python -m scripts.analysis.site_memory \
     --runs results/simulations/zno_md_100k results/simulations/zno_md_100k_extra \
     --output-dir results/analyses/site_memory/100k
   python -m scripts.analysis.site_memory \
     --runs results/simulations/zno_ic_final results/simulations/zno_md_300k_extra \
     --output-dir results/analyses/site_memory/300k
   ```

The saved study analyses use the common 0–1000 fs interval, measured from the
start of equilibration. The final window starts at 1000 fs. Its samples at 100 K
use only the 1000 fs frame. At 300 K, the nine trajectories from the longer runs
also contribute the frame at 1020 fs. When significance persists through the
observed interval at 100 K, the manuscript reports a lower bound of 1 ps.

- Rows: one per trajectory per window (mean of its frames; default 40 fs windows);
  features: C height, shortest C–slab distance and shortest distance
  between any CO₂ atom and the slab (`geometry3`). Site
  assignment columns are refused as features.
- Validation: leave one seed out; MinMax to [0, π/2] fitted on the training seeds
  (P(2x) of the ZZ map has period π); the same C (1) for every model, no tuning.
- Models: majority, nearest centroid, logistic, RBF SVM and QSVM (Qiskit
  `zz_feature_map`, statevector; `--qsvm-kernel zz_exact` computes the same kernel
  with numpy). `qsvm` is the standard ZZ map; `qsvm_bw` encodes λ·x with λ ≤ 1 chosen
  per split from the training features only (no labels) so that its kernel has the mean
  off-diagonal entry of the RBF kernel. The standard ZZ kernel is narrow (Shaydulin &
  Wild 2022); `qsvm_bw` shows how much of the gap to the SVM comes from that. The mean λ
  per window is the `qsvm_bandwidth_mean` column.
- Significance: site labels permuted within each seed, whole evaluation rerun. The
  smallest attainable p is 1/36 with 3 seeds and 1/7776 with 6.
- Memory time: end of the last window of the run of significant windows (p ≤ 0.05)
  that starts at t = 0. The first windows are identifiable by construction (every
  trajectory of a site starts from the same DFT geometry).
- Outputs: `site_memory_windows.csv`, `site_memory_predictions.csv`,
  `site_memory_features.csv`, `site_memory_summary.json`, `site_memory_curve.png`.
- Comparison of saved folders (no recomputation): `python -m
  scripts.analysis.site_memory_compare --inputs <100 K folder> <300 K folder> [sensitivity
  folders] --output-dir results/analyses/site_memory/compare` writes the memory time,
  first-window and late mean accuracy (windows from `--late-from-fs`, default 600 fs)
  per folder and model, and a figure with one panel per temperature (reference setting:
  linear entanglement, reps 1). It warns when the temperatures have different numbers
  of seeds, and refuses folders with different window widths.

### IBM Quantum account (once per machine)

The hardware runs need a saved Qiskit Runtime account. The key is stored only in
`~/.qiskit/qiskit-ibm.json` on that machine, never in a YAML file, a notebook or the
repository. In the modeling environment (`conda activate qml-zno-modeling`):

1. Sign in at [quantum.cloud.ibm.com](https://quantum.cloud.ibm.com) (an IBM Cloud
   account). The free Open Plan gives a few minutes of QPU time per period; the current
   allowance is on the dashboard.
2. Create an API key: dashboard → **API key** → **Create**. Copy it when it is shown
   (it is shown once) and keep it private.
3. Copy the instance CRN: **Instances** → your instance → its CRN, which starts with
   `crn:v1:`.
4. Save the account. The key is asked hidden and does not enter the shell history:

   ```bash
   python -m scripts.models.qml_ibm.ibm_account save --name zno
   ```

   `--overwrite` replaces an account with the same name (for example after the key
   expires); `--no-default` keeps another default account.
5. Check the login and the backend. This reads metadata only: no circuit is sent and no
   QPU time is used:

   ```bash
   python -m scripts.models.qml_ibm.ibm_account check --name zno --backend ibm_marrakesh
   ```

6. Pass `--account zno` (and `--backend`) to `site_memory_ibm.py`. Without `--account`
   the default saved account is used.

A key that leaked (pasted in a chat, committed, shared) should be deleted on the
dashboard and replaced: create a new one and run step 4 with `--overwrite`.

### On IBM Quantum hardware

`scripts/analysis/site_memory_ibm.py` evaluates the RBF SVM, the ideal QSVM and the
QSVM with kernels estimated on an IBM backend on a few windows chosen in advance, with
the same rows, splits, scaling and C:

```bash
python -m scripts.analysis.site_memory_ibm --runs results/simulations/zno_md_100k \
  --window-starts-fs 0 800 --output-dir results/analyses/site_memory/ibm_100k            # plan only
python -m scripts.analysis.site_memory_ibm --runs results/simulations/zno_md_100k \
  --window-starts-fs 0 800 --account zno --backend ibm_marrakesh \
  --output-dir results/analyses/site_memory/ibm_100k --submit                            # QPU
```

- Without `--submit` the script writes the plan (circuits, shots) and evaluates the
  classical and ideal models; it never contacts IBM. `--submit` needs a saved Qiskit
  Runtime account. `--reuse-hardware <output>/hardware_kernels` redoes the analysis from
  the saved kernels without the QPU, and refuses kernels computed on other data.
- `--scaling fixed` (default) maps every distance from 2.0–6.0 Å to [0, π/2] with no
  fit, so one kernel per window serves every split: N(N−1)/2 circuits (36 for 3 seeds,
  153 for 6). `--scaling train` fits MinMax per split as `site_memory.py` and needs one
  kernel per split.
- `--qsvm-bandwidth` sets λ of both QSVMs: `1` (default, standard ZZ map), a number, or
  `auto` (as `qsvm_bw`; with `--scaling fixed`, the median over splits, so one kernel per
  window still serves every split). Run once per bandwidth with its own `--output-dir`;
  saved hardware kernels are refused for another bandwidth.
- Quantum time: IBM can publish a job's usage after the job ends; it is read again after
  the run and stored as null (never 0) if still missing. `--reuse-hardware <dir>
  --refresh-usage` reads it later (job metadata only, no circuits) and updates the record.
- Summary of every saved hardware run (no IBM access): `python -m
  scripts.analysis.site_memory_ibm_summary --output-dir results/analyses/site_memory/ibm_summary`
  reads the `ibm_*` folders under `--root` (default `results/analyses/site_memory`),
  skips plan-only and reuse folders, refuses folders of different MD data, and writes
  `ibm_summary.csv` (per run and window: correct/p of the three models, kernel deviation,
  depth, two-qubit gates, quantum seconds), `ibm_repeats.csv` (repeated configurations:
  run-to-run kernel difference and prediction agreement), `ibm_summary.json` (totals)
  and `ibm_summary.png`.
- Hardware kernels: training diagonal 1, training matrix projected onto the PSD cone,
  test entries as measured. The off-diagonal deviation from the ideal kernel (MAE,
  RMSE, bias) and the reported quantum time are saved.

### RBF kernel width

`scripts/analysis/rbf_gamma_sweep.py` repeats the RBF SVM of a finished site-memory run
with other values of gamma, on the same windows, splits and labelings:

```bash
python -m scripts.analysis.rbf_gamma_sweep --memory results/analyses/site_memory/300k_v2 \
  --output-dir results/analyses/site_memory/rbf_gamma_300k
```

`scale_x<f>` multiplies gamma = scale by `f`; `zz_linear` and `zz_circular` match the mean
off-diagonal training entry of the standard ZZ kernel. The sweep is a sensitivity check
and does not select a model. The saved runs are `rbf_gamma_100k/` and `rbf_gamma_300k/`.
