# Analysis configuration

[zno_current.yaml](zno_current.yaml) is the default for the science, paper and model analysis workflows. Its scientific input is the saved `zno_ic_final` simulation run. For model figures, supply a completed run with `--model-run`.

The configuration selects the CO₂ reduction corrections, NEB reporting threshold, molecular dynamics desorption threshold and figure settings. Outputs are written under `results/analyses/<run-id>/`. See [Analysis](../../docs/analysis.md) and [Figures](../../docs/figures.md) for commands and output definitions.
