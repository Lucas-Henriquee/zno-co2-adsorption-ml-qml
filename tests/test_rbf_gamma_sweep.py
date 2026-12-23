"""RBF gamma sweep of the site memory on synthetic features."""

import itertools

import numpy as np
import pandas as pd
import pytest

from scripts.analysis import rbf_gamma_sweep as sweep
from scripts.analysis import site_memory as sm


def test_width_matched_gamma_reaches_the_target():
    x = np.random.default_rng(0).uniform(0, np.pi / 2, size=(12, 3))
    gamma = sweep.width_matched_gamma(x, 0.2)
    kernel = np.exp(-gamma * sweep.squared_distances(x, x))
    assert sm.mean_off_diagonal(kernel) == pytest.approx(0.2, abs=1e-6)


def test_scale_gamma_matches_the_reference_kernel():
    x = np.random.default_rng(1).uniform(0, np.pi / 2, size=(9, 3))
    kernel = np.exp(-sweep.scale_gamma(x) * sweep.squared_distances(x, x))
    np.testing.assert_allclose(kernel, sm.rbf_scale_kernel(x))


def test_memory_times_with_one_and_two_window_rules():
    starts = np.array([0.0, 40.0, 80.0, 120.0, 160.0])
    assert sweep.memory_times(np.array([0.01, 0.2, 0.01, 0.3, 0.4]), starts, 200.0, 0.05) == (40.0, 120.0)
    assert sweep.memory_times(np.full(5, 0.01), starts, 200.0, 0.05) == (200.0, 200.0)


def test_scale_reproduces_the_site_memory_svm(tmp_path):
    rng = np.random.default_rng(2)
    rows = [{"window": w, "t_start_fs": 40.0 * w, "seed": seed, "label": label,
             **{name: label * (1.0 - 0.5 * w) + rng.normal(0, 0.3) for name in sm.FEATURE_SETS["geometry3"]}}
            for w, seed, label in itertools.product(range(2), (1, 2, 3), range(3))]
    pd.DataFrame(rows).to_csv(tmp_path / "site_memory_features.csv", index=False)
    assert sweep.main(["--memory", str(tmp_path), "--factors", "1", "4", "--n-permutations", "30", "--workers", "1",
                       "--output-dir", str(tmp_path / "out")]) == 0
    windows = pd.read_csv(tmp_path / "out" / "rbf_gamma_windows.csv")
    assert set(windows["setting"]) == {"scale_x1", "scale_x4", "zz_linear", "zz_circular"}
    draws = np.random.default_rng(42)
    for window, part in pd.DataFrame(rows).groupby("window"):
        y, seeds = part["label"].to_numpy(), part["seed"].to_numpy()
        cache = sm.SplitCache(part[sm.FEATURE_SETS["geometry3"]].to_numpy(), seeds, None)
        labelings, _ = sm.within_seed_relabelings(y, seeds, 30, draws)
        observed = sm.balanced_accuracy(y, sm.loso_predictions(cache, y, "svm_rbf", 1.0, 42))
        null = [sm.balanced_accuracy(v, sm.loso_predictions(cache, v, "svm_rbf", 1.0, 42)) for v in labelings]
        row = windows[(windows["setting"] == "scale_x1") & (windows["window"] == window)].iloc[0]
        assert row["balanced_accuracy"] == pytest.approx(observed)
        assert row["p_value"] == pytest.approx((1 + sum(v >= observed - 1e-12 for v in null)) / 31)
