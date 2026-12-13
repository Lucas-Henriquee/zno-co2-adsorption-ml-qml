# Generated datasets

[zno_ic_final_datasets](zno_ic_final_datasets/) is the saved dataset from the reference simulation. Generate a new dataset with `python -m scripts.workflows.run_datasets`.

Each run stores its configuration, manifest and logs under `data/generated/<run-id>/`. The `tddft/` and `multitech/` subdirectories are written only when selected. New run directories are ignored by Git.

See the [dataset workflow](../../docs/datasets.md) for inputs and commands.
