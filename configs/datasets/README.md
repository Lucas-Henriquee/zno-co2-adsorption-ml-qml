# Dataset configuration

[zno_existing_results.yaml](zno_existing_results.yaml) reads the reference simulation at `results/simulations/zno_ic_final` and writes to a new directory under `data/generated/`. Override the input with `--source-results`.

| Method | Required input | Output |
| --- | --- | --- |
| `tddft` | TDDFT summary and transition files | Reference tables for the isolated CO₂ spectra |
| `multitech` | DFT summary and production MD frames | DFT descriptor table, MD windows and one row per trajectory |

The multitech summary includes TDDFT and CO₂ reduction descriptors when available. MD windows use production frames only. Their common length follows the configured block length or the estimated autocorrelation, and `group` identifies the trajectory for model validation.

See the [dataset workflow](../../docs/datasets.md) and the [column reference](../../docs/datasets_reference.md).
