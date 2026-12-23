"""Sensitivity of the RBF SVM site memory to the kernel width gamma.

Reads ``site_memory_features.csv`` of a finished ``scripts.analysis.site_memory`` run and
repeats its leave-one-seed-out evaluation and within-seed permutation test with other
values of gamma. The labelings are drawn as in that run (same random state, one stream
over the windows), so gamma = scale reproduces its accuracies and p-values.

Settings, all computed per split from the scaled training features only:

* ``scale_x<f>``: f times gamma = scale, for the factors in ``--factors``.
* ``zz_linear`` and ``zz_circular``: gamma whose RBF kernel has the mean off-diagonal
  training entry of the standard ZZ kernel (lambda = 1, one repetition) with that
  entanglement. This matches the mean similarity between training samples only; the two
  kernels can still distribute the similarities differently.

Outputs in ``--output-dir``: ``rbf_gamma_windows.csv`` (one row per setting and window) and
``rbf_gamma_summary.csv`` (site-memory time with the one- and two-window rules and late
mean balanced accuracy).

Example:
    python -m scripts.analysis.rbf_gamma_sweep \\
      --memory results/analyses/site_memory/300k_v2 \\
      --output-dir results/analyses/site_memory/rbf_gamma_300k
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.analysis import site_memory as sm
from scripts.models.qml.zz_kernel import zz_kernel

FACTORS = (0.0625, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
ZZ_SETTINGS = {"zz_linear": "linear", "zz_circular": "circular"}


def squared_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.sum((a[:, None, :] - b[None, :, :]) ** 2, axis=-1)


def scale_gamma(train_x: np.ndarray) -> float:
    variance = float(train_x.var())
    return 1.0 / (train_x.shape[1] * variance) if variance > 0 else 1.0


def width_matched_gamma(train_x: np.ndarray, target: float) -> float:
    """gamma whose RBF kernel on train_x has mean off-diagonal entry `target` (bisection)."""
    squared = squared_distances(train_x, train_x)
    low, high = 1e-6, 1e6  # the mean entry decreases monotonically with gamma
    for _ in range(200):
        middle = float(np.sqrt(low * high))
        if sm.mean_off_diagonal(np.exp(-middle * squared)) > target:
            low = middle
        else:
            high = middle
    return float(np.sqrt(low * high))


def split_gammas(train_x: np.ndarray, factors) -> dict[str, float]:
    base = scale_gamma(train_x)
    gammas = {f"scale_x{factor:g}": factor * base for factor in factors}
    for name, entanglement in ZZ_SETTINGS.items():
        target = sm.mean_off_diagonal(zz_kernel(train_x, reps=1, entanglement=entanglement))
        gammas[name] = width_matched_gamma(train_x, target)
    return gammas


def evaluate_window(task) -> list[dict]:
    from sklearn.svm import SVC

    window, start, X, y, seeds, labelings, factors, c = task
    splits = []
    for seed in sorted(set(seeds.tolist())):
        test = seeds == seed
        train_x, test_x = sm.scale_features(X[~test], X[test])
        splits.append((~test, test, squared_distances(train_x, train_x), squared_distances(test_x, train_x),
                       split_gammas(train_x, factors)))
    rows = []
    for name in splits[0][4]:
        kernels = [(train, test, np.exp(-gammas[name] * k_train), np.exp(-gammas[name] * k_test))
                   for train, test, k_train, k_test, gammas in splits]

        def accuracy(labels: np.ndarray) -> float:
            predicted = np.empty_like(labels)
            for train, test, k_train, k_test in kernels:
                model = SVC(kernel="precomputed", C=c, class_weight="balanced").fit(k_train, labels[train])
                predicted[test] = model.predict(k_test)
            return sm.balanced_accuracy(labels, predicted)

        observed = accuracy(y)
        null = np.array([accuracy(labels) for labels in labelings])
        rows.append({
            "setting": name, "window": window, "t_start_fs": start,
            "gamma_over_scale_mean": float(np.mean([gammas[name] / gammas["scale_x1"] for *_, gammas in splits])),
            "mean_off_diagonal": float(np.mean([sm.mean_off_diagonal(k[2]) for k in kernels])),
            "balanced_accuracy": observed,
            "p_value": float((1 + np.sum(null >= observed - 1e-12)) / (1 + len(null))),
        })
    return rows


def memory_times(p_values: np.ndarray, starts: np.ndarray, end: float, alpha: float) -> tuple[float, float]:
    """Start of the first non-significant window, and of the first two consecutive ones (else `end`)."""
    failed = p_values > alpha
    pairs = failed[:-1] & failed[1:]
    one = float(starts[np.argmax(failed)]) if failed.any() else end
    two = float(starts[:-1][np.argmax(pairs)]) if pairs.any() else end
    return one, two


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--memory", type=Path, required=True, help="Output folder of scripts.analysis.site_memory.")
    parser.add_argument("--factors", type=float, nargs="+", default=list(FACTORS))
    parser.add_argument("--c", type=float, default=1.0)
    parser.add_argument("--n-permutations", type=int, default=1000)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--late-from-fs", type=float, default=600.0)
    parser.add_argument("--end-fs", type=float, default=1000.0, help="End of the common observation interval.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if 1.0 not in args.factors:
        raise SystemExit("[rbf-gamma] --factors must include 1, the gamma = scale reference.")

    features = pd.read_csv(args.memory / "site_memory_features.csv")
    rng = np.random.default_rng(args.random_state)
    tasks = []
    for window, part in features.groupby("window"):
        part = part.sort_values(["seed", "label"])
        y, seeds = part["label"].to_numpy(dtype=int), part["seed"].to_numpy(dtype=int)
        labelings, _ = sm.within_seed_relabelings(y, seeds, args.n_permutations, rng)
        tasks.append((window, float(part["t_start_fs"].iloc[0]), part[sm.FEATURE_SETS["geometry3"]].to_numpy(float),
                      y, seeds, labelings, args.factors, args.c))
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers) as pool:
            results = list(pool.map(evaluate_window, tasks))
    else:
        results = [evaluate_window(task) for task in tasks]
    windows = pd.DataFrame([row for rows in results for row in rows])

    summary = []
    for name, part in windows.groupby("setting", sort=False):
        part = part.sort_values("t_start_fs")
        one, two = memory_times(part["p_value"].to_numpy(), part["t_start_fs"].to_numpy(), args.end_fs, args.alpha)
        late = part[part["t_start_fs"] >= args.late_from_fs]
        summary.append({
            "setting": name, "gamma_over_scale_mean": part["gamma_over_scale_mean"].mean(),
            "mean_off_diagonal": part["mean_off_diagonal"].mean(), "memory_fs": one, "memory_two_window_fs": two,
            "lower_bound": bool((part["p_value"] <= args.alpha).all()),
            "late_mean_balanced_accuracy": late["balanced_accuracy"].mean(),
        })
    args.output_dir.mkdir(parents=True, exist_ok=True)
    windows.to_csv(args.output_dir / "rbf_gamma_windows.csv", index=False)
    table = pd.DataFrame(summary)
    table.to_csv(args.output_dir / "rbf_gamma_summary.csv", index=False)
    print(table.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
