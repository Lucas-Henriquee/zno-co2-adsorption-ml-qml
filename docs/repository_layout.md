# Repository layout

```text
QML_ZnO/
├── README.md
├── requirements.txt           # pip packages for the saved-data analysis (no GPAW)
├── bin/                       # run_simulations.sh, run_datasets.sh, run_models.sh, run_analysis.sh, run_all.sh
├── configs/                   # simulations/, datasets/, models/, analysis/
├── environments/              # conda environment files, requirements-modeling.txt, requirements-dev.txt
├── scripts/
│   ├── workflows/             # modules behind the launchers, run_status
│   ├── environment/           # setup_environment.sh, check_environment.sh
│   ├── simulations/           # dft (incl. build_geometries), tddft, co2rr, md, neb
│   ├── datasets/
│   ├── models/                # ml, qml, qml_ibm, benchmarks, evaluate_grouped
│   ├── analysis/
│   ├── visualization/
│   └── common/
├── data/
│   ├── geometries/ZnO/        # starting structures
│   └── generated/<run-id>/    # dataset runs
├── results/
│   ├── simulations/<run-id>/
│   ├── models/<run-id>/
│   ├── analyses/<run-id>/
│   └── workflows/<run-id>/    # bin/run_all.sh manifests and logs
├── notebooks/                 # zno-co2-simulations.ipynb, zno-co2-analysis.ipynb, zno-co2-models.ipynb, launchers
├── docs/
└── tests/
```

- Run Python modules from the repository root, e.g.
  `python -m scripts.simulations.md.run_md --help`.
- Without `--run-id` the stage launchers number runs (`simulation_01`, `dataset_01`,
  `analysis_01`, `<method>_01` for models). Run directories are ignored by Git; their
  READMEs document the layout.
