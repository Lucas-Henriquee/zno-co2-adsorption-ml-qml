# Model Comparison Report

- Completed model runs: 2
- Shared train/test split: yes
- Dataset samples used: 30

## Results

| Rank | Model | Balanced accuracy | Macro F1 | Train-test gap | Diagnosis |
|---:|---|---:|---:|---:|---|
| 1 | Local QSVM | 0.7778 | 0.7500 | 0.0317 | no_obvious_train_test_gap |
| 2 | Classical SVM | 0.5556 | 0.4405 | 0.3968 | possible_overfitting |

## Interpretation Boundary

These values describe one controlled split of windows derived from one MD trajectory per adsorption site. They do not establish generalization to unseen trajectories or materials, and they do not demonstrate quantum advantage.

Use multiple independent trajectories, repeated seeds, uncertainty intervals, and grouped validation before drawing comparative scientific conclusions.
