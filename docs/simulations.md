# Simulations

`bin/run_simulations.sh` (or `python -m scripts.workflows.run_simulations` inside the
simulation environment) runs the GPAW methods of `scripts/simulations/` into an
isolated run directory, `results/simulations/<run-id>/`.

```bash
bin/run_simulations.sh all --dry-run
bin/run_simulations.sh dft --run-id zno_dft_01
bin/run_simulations.sh dft tddft --run-id zno_optical_01
bin/run_simulations.sh md neb --run-id zno_dynamics_01
bin/run_simulations.sh all --run-id zno_dft_01 --resume
```

Environment selection: [environments/README.md](../environments/README.md).
`notebooks/zno-co2-simulations.ipynb` calls the same module.

## Methods

`geometry`, `dft`, `tddft`, `co2rr` (alias `pathways`), `md`, `neb`, or `all`.
Prerequisites are added automatically: `geometry` -> `dft` -> {`tddft`, `co2rr`, `md`,
`neb`}. For example, `tddft` resolves to `geometry, dft, tddft`.

## Options

| Option | Effect |
| --- | --- |
| `--config PATH` | YAML file (default `configs/simulations/zno_production.yaml`; with `--resume`, the run's `config.yaml`) |
| `--run-id NAME` | Run directory name (letters, digits, `.`, `_`, `-`); default: next `simulation_NN` |
| `--resume` | Continue an existing run; needs `--run-id` |
| `--retry-failed` | With `--resume`: archive outputs of failed/interrupted methods to `failed_attempts/` and rerun them |
| `--no-dependencies` | Do not add prerequisites; refused without `--resume` when a selected method has prerequisites |
| `--dry-run` | Validate and print the commands; creates nothing |
| `--materials ZnO` | Comma-separated material override |
| `--sites top_metal,bridge` | Comma-separated site override; NEB needs at least two sites |
| `--mpi-processes N` | Override `execution.mpi.processes` |
| `--list-methods` | Print the methods |

`carbonate` and `tridentate` are exploratory sites, accepted only with `geometry` and
`dft` (e.g. `dft --sites carbonate`).

## Run directory and resume

- A new run copies the configuration to `config.yaml` and writes `run_manifest.json`
  (commands, configuration hash, environment name, package versions, materials, sites,
  MPI processes, per-method status and timestamps). An existing run directory is
  never reused without `--resume`.
- `--resume` without `--config` reads the run's `config.yaml` snapshot. A config file
  whose hash differs from the recorded one is refused, so an edited reference YAML
  cannot continue an old run.
- Resume also refuses a different environment name, package versions, materials,
  sites, MPI process count or `OMP_NUM_THREADS`. The launcher, `python -m` and the
  notebook record the same environment name (a prefix path by its last component).
  If the recorded name differs (`environment` in `run_manifest.json`) but it is the
  same environment, set `QML_ZNO_ACTIVE_ENVIRONMENT=<recorded name>`.
- `run_simulations` writes only the method outputs. The CO₂RR corrections, NEB tables
  and MD trajectory analysis are analysis methods (`bin/run_analysis.sh science` or
  `paper`, [analysis](analysis.md)).
- One invocation per run: `run_simulations` holds an exclusive lock on
  `<run>/.run_simulations.lock` until it exits. A second invocation on the same run
  (for example a `--resume --retry-failed` while the first is alive) stops with
  "another run_simulations is using this run". `run_md` also locks each trajectory
  (see MD below), also when started by hand.
- Completed methods are skipped. A method with status `failed` or `running`
  (interrupted) stops the run unless `--retry-failed` is given; otherwise use a new
  run ID.
- `--resume --dry-run` only prints the plan; the manifest checks run without
  `--dry-run`.

Run layout: [results/simulations/README.md](../results/simulations/README.md).

## Status dashboard

Read-only; without a run ID it shows the most recently modified run.

```bash
python -m scripts.workflows.run_status zno_run_01
FORCE_COLOR=1 watch -c -n 60 python -m scripts.workflows.run_status zno_run_01
```

Options: `--tz ZONE` (default Brasília time), `--stale-minutes N`, `--no-color`.

## Configuration

`configs/simulations/zno_production.yaml` is the reference configuration. MD and NEB
read their remaining settings from the run's `config.yaml`; CO₂RR reads its
thermochemistry from the `--config` file. The CLI defaults of the standalone DFT,
CO₂RR, MD and NEB scripts equal the YAML (checked by tests), except that a standalone
`run_md.py` without `--seeds` and outside a run directory runs seed 1234 only.

| Setting | Value |
| --- | --- |
| Cutoff / k-points (periodic methods) | 500 eV / 2×3×1 |
| DFT | BFGS, fmax 0.05 eV/Å, 180 steps + 1 continued block |
| TDDFT (isolated CO₂ in its adsorbed geometry, no slab) | fd, h = 0.25 Å, 18 Å box, 68 converged + 8 buffer bands, `jend` = last converged band, 30 eV window, bright if f >= 0.001 |
| CO₂RR | fmax 0.05 eV/Å, 260 steps; vibrations on, 298.15 K, 0 V vs RHE |
| MD | Langevin, 300 K, 1 fs, friction 0.01 fs⁻¹, 500 equilibration + 1500 production steps, log every 20 steps, seeds 1234, 2345, 3456 |
| NEB | 3 internal images, idpp, FIRE, 300 steps; plain NEB to fmax 0.08, then 0.05 eV/Å; pairs top_metal–bridge, bridge–top_oxygen |
| MPI | 6 processes, `OMP_NUM_THREADS=1` |

- MD: equilibration frames are written separately and never used for descriptors.
  Each seed is an independent trajectory, `md/<material>/<site>/seed_<n>/`.
- MD lock: each trajectory holds an exclusive lock on `seed_<n>/.run_md.lock` (the
  file holds the PID of the owner). A second `run_md` on the same seed (for example
  two shell loops started twice) stops before writing anything and names that PID.
- MD skip: a seed whose production is complete in `md_production_frames.csv`
  (`production_steps / log_interval + 1` frames) and recorded in `md_site_summary.csv`
  with the same time step, friction, temperature, equilibration and production steps,
  cutoff, k-points, DFT profile and `rng_stream` is skipped. A seed directory with an
  incomplete production, or one made with other settings, stops with a message and is
  recomputed only with `--overwrite` (which also reruns complete seeds). There is no
  restart from the middle of a trajectory.
- MD random stream (`methods.md.rng_stream`): `shared` seeds one generator with the
  seed only, so sites with the same seed and atom ordering get the same velocities and
  Langevin noise sequence; `per_site` (reference YAML) derives it from
  `SeedSequence([seed, site index])`, with the fixed index `top_metal` 0, `top_oxygen`
  1, `bridge` 2, `carbonate` 3, `tridentate` 4 (`run_md.SITE_RNG_INDEX`). A run whose
  `config.yaml` lacks the key (e.g. `zno_ic_final`) keeps `shared`, so it stays
  reproducible. The value is written to `md_site_summary.csv` and the frame tables.
- OpenMP: the MD, DFT, TDDFT, CO₂RR and NEB entry points (and `relax_neb_image`) set
  `OMP_NUM_THREADS=1` before GPAW is imported unless it is already set; the launchers
  and the notebook set it from `execution.omp_num_threads`. `md_site_summary.csv`
  records the value used (`omp_num_threads`).
- NEB: the second phase climbs only when an internal image is above both endpoints;
  otherwise the plain NEB continues. Barriers <= 0.03 eV (`barrier_resolution_ev`)
  are reported as not resolved. With 6 processes each image gets 2 ranks.
- CO₂RR free energies are stored as computed (variant a). The analysis method
  `co2rr_corrections` adds variants b (quasi-harmonic floor) and c (b + PBE gas
  corrections CO₂ +0.19 eV, CO -0.24 eV) in the analysis run; every analysis uses the
  configured variant (`methods.co2rr_corrections.variant`, c).

A finished process does not prove optimizer or SCF convergence; check the method logs
before using the outputs.

## Dispersion correction (PBE-D3)

`methods.dft.dispersion` is `none` (reference YAML) or `d3bj`: Grimme D3 with
Becke-Johnson damping and PBE parameters, from simple-dftd3 (`dftd3-python` in
`environments/simulation.yaml`). The D3 energy and forces are added to the PBE ones
(`ase.calculators.mixing.SumCalculator`); the PBE density is unchanged, so the band
gaps and `.gpw` files are those of PBE.

- Every DFT term uses it: clean slab, CO₂ reference and adsorbed sites, so E_ads is a
  PBE-D3 difference. `dft_summary.csv` records `dispersion`,
  `clean_dispersion_energy_ev` and `adsorbed_dispersion_energy_ev`; rows of another
  dispersion are not merged into a run.
- NEB and `relax_neb_image` read the dispersion of the endpoints from
  `dft_summary.csv` and stop when the two endpoints differ.
- MD reads the dispersion of each site from `dft_summary.csv` and adds it to the
  forces at every step; `md_site_summary.csv` records it, and a seed recorded with
  another dispersion is not reused.
- CO₂RR supports PBE without dispersion only and stops on a `d3bj` row.
- The lattice constant and the initial geometries are those of the PBE runs.

`configs/simulations/zno_d3_stage1.yaml` (branch `explore/pbe-d3-sites`) equals the
reference YAML except for `dispersion: d3bj`. Run only the NEB, which pulls in geometry
and DFT:

```bash
bin/run_simulations.sh neb --config configs/simulations/zno_d3_stage1.yaml --run-id zno_d3_stage1
```

`configs/simulations/zno_md_300k_d3.yaml` repeats the 300 K AIMD of
`zno_md_300k_extra` (seeds 4567, 5678, 6789) with `dispersion: d3bj`, as a sensitivity
test of the site memory to dispersion:

```bash
bin/run_simulations.sh md --config configs/simulations/zno_md_300k_d3.yaml --run-id zno_md_300k_d3
```

## Optional: relax a NEB image

When a NEB band has an internal image below both endpoints (`endpoint_not_minimum`),
relax that image as a free structure with the run's DFT settings:

```bash
mpiexec -n 6 gpaw python -m scripts.simulations.neb.relax_neb_image \
  --results-dir results/simulations/<run-id> --pair top_metal_to_bridge --image 3 \
  --fmax 0.02 --steps 300
```

It reads `neb/<material>/<pair>/neb_final_images.traj` and writes
`neb/<material>/<pair>/image<N>_relaxed/` (structure, trajectory, log and a JSON with
energy, fmax, steps, convergence, energy relative to each endpoint and the implied
E_ads). An existing folder is kept unless `--overwrite` is given. It is not a
`run_simulations` method and is not recorded in `run_manifest.json`.
