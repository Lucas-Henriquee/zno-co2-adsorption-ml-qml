# Model configuration

These configurations run the grouped dataset benchmarks. The paper's time-resolved classification uses the separate [site-memory workflow](../../docs/analysis.md#site-memory-time-resolved-site-identification).

| File | Use |
| --- | --- |
| [zno_local.yaml](zno_local.yaml) | Local SVM/QSVM, grouped 30% holdout, plus grouped evaluation by default |
| [zno_ibm_plan.yaml](zno_ibm_plan.yaml) | Matched local/IBM holdout on up to 12 rows from as many trajectories as possible |

The `group` column identifies the trajectory. Train/test splits and cross-validation keep its rows together. A holdout needs at least two trajectories per class. Enable cross-validation only with at least three per class.

Both models use training-fold MinMax scaling by default. The `md3` and `md_mic5` feature sets are described in the [dataset reference](../../docs/datasets_reference.md#md-features-windows-and-trajectories).

- `holdout` runs a grouped train/test split. IBM runs always use this protocol.
- `grouped_27` also runs every split leaving one trajectory per site out and leave-one-trajectory-out, with nested tuning and trajectory-label permutation tests.

The IBM kernel diagonal defaults to `ideal` (the training diagonal is fixed at one). `measured` and `measured_normalized` use additional circuits.

For commands, outputs and hardware submission, see [Models](../../docs/models.md).
