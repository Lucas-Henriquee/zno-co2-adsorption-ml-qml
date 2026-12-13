# Analysis runs

- [Site memory](site_memory/) contains the saved study outputs, including the IBM kernels.
- [Atomistic manuscript figures](zno_ic_final_paper_v2/paper/) contains the reference figures and their data.

New runs of `python -m scripts.workflows.run_analysis` write a configuration, manifest and logs under `results/analyses/<run-id>/`. Results go to `science/`, `paper/` or `models/`, depending on the selected method. The paper directory includes a figure registry with the input and checksum for each output.

Commands and options: [Analysis](../../docs/analysis.md) and [Figures](../../docs/figures.md).
