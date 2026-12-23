"""Compare the AIMD of a PBE run and a PBE-D3(BJ) run with the same seeds.

Reads ``md/<material>/<site>/md_frame_analysis.csv`` of both runs (written by
``scripts.analysis.md_trajectory_analysis``) and writes, in ``--output-dir``:

* ``supp_md_d3.png`` / ``.pdf``: one row per descriptor and one column per site, one line
  per trajectory. The shaded area is the equilibration stage.
* ``supp_md_d3_data.csv``: the plotted values.
* ``paired_production_means.csv``: production mean of each descriptor per site and seed
  with both functionals, and the difference PBE-D3(BJ) minus PBE.

Example:
    python -m scripts.visualization.md_dispersion_comparison \\
      --pbe-run results/simulations/zno_md_300k_extra \\
      --d3-run results/simulations/zno_md_300k_d3 \\
      --output-dir results/analyses/site_memory/d3_sensitivity_300k
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

SITES = {"top_metal": "Top metal", "top_oxygen": "Top oxygen", "bridge": "Bridge"}
DESCRIPTORS = {
    "c_height_top_plane_ang": "C height above the\ntop plane (Å)",
    "c_min_slab_distance_ang": "Shortest C–surface\ndistance (Å)",
    # Minimum over the three CO2 atoms (O, C, O), not over the oxygens only.
    "c_o_min_slab_distance_ang": "Shortest CO$_2$–surface\ndistance, any atom (Å)",
}
METHODS = {"pbe": ("PBE", "#8c8c8c"), "d3bj": ("PBE-D3(BJ)", "#3949ab")}
LINE_STYLES = ("-", "--", ":", "-.")


def load_run(run: Path, method: str, material: str = "ZnO") -> pd.DataFrame:
    frames = []
    for site in SITES:
        path = run / "md" / material / site / "md_frame_analysis.csv"
        if not path.is_file():
            raise SystemExit(f"[md-d3] missing {path}; run scripts.analysis.md_trajectory_analysis first.")
        frames.append(pd.read_csv(path).assign(site=site, method=method))
    return pd.concat(frames, ignore_index=True)


def load_pair(pbe_run: Path, d3_run: Path, material: str = "ZnO") -> pd.DataFrame:
    data = pd.concat([load_run(pbe_run, "pbe", material), load_run(d3_run, "d3bj", material)], ignore_index=True)
    trajectories = {method: set(zip(part["site"], part["seed"])) for method, part in data.groupby("method")}
    if trajectories["pbe"] != trajectories["d3bj"]:
        raise SystemExit("[md-d3] the two runs must hold the same sites and seeds.")
    return data


def paired_means(data: pd.DataFrame) -> pd.DataFrame:
    """Production means per site and seed: PBE, PBE-D3(BJ) and their difference."""
    production = data[data["phase"] == "production"]
    means = production.groupby(["site", "seed", "method"])[list(DESCRIPTORS)].mean().unstack("method")
    table = pd.DataFrame(index=means.index)
    for name in DESCRIPTORS:
        table[f"{name}_pbe"] = means[(name, "pbe")]
        table[f"{name}_d3bj"] = means[(name, "d3bj")]
        table[f"{name}_difference"] = means[(name, "d3bj")] - means[(name, "pbe")]
    return table.loc[list(SITES)].reset_index()


def plot(data: pd.DataFrame, equilibration_steps: float, timestep_fs: float = 1.0):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import MultipleLocator

    seeds = sorted(data["seed"].unique())
    if len(seeds) > len(LINE_STYLES):
        raise SystemExit(f"[md-d3] at most {len(LINE_STYLES)} seeds can be told apart.")
    styles = dict(zip(seeds, LINE_STYLES))
    with plt.rc_context({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False}):
        fig, axes = plt.subplots(len(DESCRIPTORS), len(SITES), figsize=(7.2, 7.0), sharex=True, sharey="row",
                                 constrained_layout=True)
        for column, (site, title) in enumerate(SITES.items()):
            for row, (name, label) in enumerate(DESCRIPTORS.items()):
                ax = axes[row][column]
                ax.axvspan(0, equilibration_steps * timestep_fs, color="#ececec", zorder=0, linewidth=0)
                for method, (_, color) in METHODS.items():
                    for seed in seeds:
                        part = data[(data["method"] == method) & (data["site"] == site) & (data["seed"] == seed)]
                        part = part.sort_values("step")
                        ax.plot(part["step"] * timestep_fs, part[name], color=color, linestyle=styles[seed],
                                linewidth=1.2)
                ax.tick_params(labelleft=True, labelbottom=True)
                ax.xaxis.set_major_locator(MultipleLocator(250))
                ax.yaxis.set_major_locator(MultipleLocator(0.5))
                ax.set_xlabel("Time (fs)")
                if column == 0:
                    ax.set_ylabel(label)
                if row == 0:
                    ax.set_title(title, fontsize=9)
                letter = "abcdefghi"[row * len(SITES) + column]
                ax.text(0.0, 1.03, f"({letter})", transform=ax.transAxes, fontweight="bold", ha="right")
        handles = [Line2D([], [], color=color, label=label) for label, color in METHODS.values()]
        handles += [Line2D([], [], color="black", linestyle=styles[seed], label=f"Seed {seed}") for seed in seeds]
        handles.append(Patch(color="#e4e4e4", label="Equilibration"))
        fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), columnspacing=1.2,
                   handlelength=2.2, frameon=False)
    return fig


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pbe-run", type=Path, required=True)
    parser.add_argument("--d3-run", type=Path, required=True)
    parser.add_argument("--material", default="ZnO")
    parser.add_argument("--timestep-fs", type=float, default=1.0)
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    data = load_pair(args.pbe_run, args.d3_run, args.material)
    # The last equilibration frame is also the first production frame: plotted once.
    plotted = data.sort_values("phase").drop_duplicates(["method", "site", "seed", "step"])
    equilibration = data.loc[data["phase"] == "equilibration", "step"].max()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig = plot(plotted, equilibration, args.timestep_fs)
    fig.savefig(args.output_dir / "supp_md_d3.png", dpi=args.dpi)
    fig.savefig(args.output_dir / "supp_md_d3.pdf")
    columns = ["method", "site", "seed", "phase", "step", *DESCRIPTORS]
    plotted.sort_values(["method", "site", "seed", "step"])[columns].to_csv(
        args.output_dir / "supp_md_d3_data.csv", index=False)
    table = paired_means(data)
    table.to_csv(args.output_dir / "paired_production_means.csv", index=False)
    for name in DESCRIPTORS:
        difference = table[f"{name}_difference"]
        print(f"[md-d3] {name}: mean difference {difference.mean():+.2f} A, "
              f"{int((difference < 0).sum())} of {len(difference)} pairs closer with D3(BJ)")
    print(f"[md-d3] wrote {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
