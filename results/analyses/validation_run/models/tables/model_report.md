# Model Comparison Report

- Completed model runs: 2
- Excluded unsuccessful runs: 0
- Shared train/test split: yes
- Dataset sample counts across runs: 30

## Results

| Rank | Model | Balanced accuracy | Macro F1 | Train-test gap | Diagnosis |
|---:|---|---:|---:|---:|---|
| 1 | Local QSVM | 0.7778 | 0.7500 | 0.0317 | no_obvious_train_test_gap |
| 2 | Classical SVM | 0.5556 | 0.4405 | 0.3968 | possible_overfitting |

## Interpretation Boundary

The ordering summarizes the recorded test scores. It is not a statistical significance test or evidence of quantum advantage. Dataset provenance and independent sampling units must be checked before interpreting generalization.

Use multiple independent trajectories, repeated seeds, uncertainty intervals, and grouped validation before drawing comparative scientific conclusions.

Recorded random seeds: 42.
