"""Paired PBE and PBE-D3(BJ) AIMD comparison on synthetic trajectories."""

import pandas as pd
import pytest

from scripts.visualization import md_dispersion_comparison as mdc


def write_run(root, shift, seeds=(1, 2)):
    for site in mdc.SITES:
        rows = []
        for seed in seeds:
            for phase, steps in (("equilibration", (0, 20, 40)), ("production", (40, 60, 80))):
                for step in steps:
                    # The equilibration is far off, so it must not enter the production means.
                    value = (9.0 if phase == "equilibration" else 3.0) + shift
                    rows.append({"seed": seed, "phase": phase, "step": step, **{name: value for name in mdc.DESCRIPTORS}})
        folder = root / "md" / "ZnO" / site
        folder.mkdir(parents=True)
        pd.DataFrame(rows).to_csv(folder / "md_frame_analysis.csv", index=False)
    return root


def test_outputs_and_paired_production_means(tmp_path):
    pbe, d3 = write_run(tmp_path / "pbe", 0.0), write_run(tmp_path / "d3", -0.4)
    out = tmp_path / "out"
    assert mdc.main(["--pbe-run", str(pbe), "--d3-run", str(d3), "--output-dir", str(out), "--dpi", "50"]) == 0
    table = pd.read_csv(out / "paired_production_means.csv")
    assert len(table) == 6
    for name in mdc.DESCRIPTORS:
        assert table[f"{name}_pbe"].tolist() == pytest.approx([3.0] * 6)
        assert table[f"{name}_difference"].tolist() == pytest.approx([-0.4] * 6)
    # Two methods, three sites, two seeds, five distinct steps (the shared frame counts once).
    assert len(pd.read_csv(out / "supp_md_d3_data.csv")) == 2 * 3 * 2 * 5
    assert (out / "supp_md_d3.png").is_file() and (out / "supp_md_d3.pdf").is_file()


def test_runs_with_different_seeds_are_refused(tmp_path):
    pbe, d3 = write_run(tmp_path / "pbe", 0.0), write_run(tmp_path / "d3", 0.0, seeds=(1, 3))
    with pytest.raises(SystemExit, match="same sites and seeds"):
        mdc.load_pair(pbe, d3)
