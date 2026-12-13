"""Checks for workflow entry points and repository layout."""

import ast
from contextlib import redirect_stdout
import importlib
import io
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import yaml

from scripts.workflows import run_simulations as simulations

ROOT = Path(__file__).resolve().parents[1]


class OrganizationTests(unittest.TestCase):
    def test_python_syntax(self):
        for path in (ROOT / "scripts").rglob("*.py"):
            with self.subTest(path=path):
                ast.parse(path.read_text(), filename=str(path))

    def test_notebook_syntax(self):
        notebook = ROOT / "notebooks/zno-co2-simulations.ipynb"
        for cell in json.loads(notebook.read_text())["cells"]:
            if cell["cell_type"] == "code":
                ast.parse("".join(cell["source"]))

    def test_notebook_resolves_root_from_both_locations(self):
        notebook = json.loads((ROOT / "notebooks/zno-co2-simulations.ipynb").read_text())
        initialization = next(cell for cell in notebook["cells"] if cell["cell_type"] == "code")
        previous = Path.cwd()
        try:
            for directory in (ROOT, ROOT / "notebooks"):
                with self.subTest(directory=directory), redirect_stdout(io.StringIO()):
                    os.chdir(directory)
                    namespace = {}
                    exec("".join(initialization["source"]), namespace)
                    self.assertEqual(namespace["PROJECT_ROOT"], ROOT)
                    self.assertEqual(namespace["NOTEBOOK_DIR"], ROOT / "notebooks")
        finally:
            os.chdir(previous)

    def test_flattened_repository_paths(self):
        self.assertFalse((ROOT / "undergrads").exists())
        self.assertFalse((ROOT / "qml-co2-splitting-mo").exists())
        for module_name in ("run_simulations", "run_datasets", "run_models", "run_analysis"):
            source = ROOT / "scripts/workflows" / (module_name + ".py")
            tree = ast.parse(source.read_text())
            assignment = next(node for node in tree.body if isinstance(node, ast.Assign)
                              and any(isinstance(target, ast.Name) and target.id == "PROJECT_ROOT"
                                      for target in node.targets))
            expression = compile(ast.Expression(assignment.value), str(source), "eval")
            self.assertEqual(eval(expression, {"Path": Path, "__file__": str(source)}), ROOT)
        from scripts.common import project_config
        self.assertEqual(project_config.ROOT_DIR, ROOT)

    def test_launcher_arguments_match_restored_scripts(self):
        config = simulations.load_config(ROOT / "configs/simulations/zno_production.yaml")
        for method in simulations.METHOD_ORDER:
            module = importlib.import_module(simulations.MODULES[method])
            for command in simulations.build_commands(method, config, ["ZnO"], ["top_metal", "bridge"], 1):
                with self.subTest(method=method), patch.object(sys, "argv", [command[2], *command[3:]]):
                    module.parse_args()

    def test_notebook_runs_the_workflow_with_the_yaml(self):
        """The notebook drives run_simulations with the reference YAML; it holds no method settings."""
        notebook = json.loads((ROOT / "notebooks/zno-co2-simulations.ipynb").read_text())
        values = {}
        sources = []
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            source = "".join(cell["source"])
            sources.append(source)
            for node in ast.parse(source).body:
                if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                    try:
                        values[node.targets[0].id] = ast.literal_eval(node.value)
                    except (ValueError, TypeError):
                        pass
        code = "\n".join(sources)
        config = yaml.safe_load((ROOT / "configs/simulations/zno_production.yaml").read_text())
        self.assertIn("scripts.workflows.run_simulations", code)
        self.assertIn('"zno_production.yaml"', code)
        self.assertNotIn("scripts.simulations.", code)
        for stale in ("DFT_STEPS", "MD_STEPS", "NEB_FMAX", "MPI_CORES", "TDDFT_MAX_TRANSITIONS"):
            self.assertNotIn(stale, values)
        self.assertEqual(values["MPI_PROCESSES"], config["execution"]["mpi"]["processes"])
        self.assertEqual(config["execution"]["mpi"]["processes"], 6)
        self.assertNotIn("random_seed", config["methods"]["md"])
        self.assertEqual(config["execution"]["mpi"]["extra_args"], ["--mca", "btl", "self,vader"])


def test_failed_benchmark_writes_report_and_exits_nonzero(tmp_path, monkeypatch):
    import csv

    import pytest

    from scripts.models.benchmarks import run_benchmarks

    dataset = ROOT / "data/generated/zno_ic_final_datasets/multitech/md_window_unique_dataset.csv"
    monkeypatch.setattr(sys, "argv", [
        "run_benchmarks", "--models", "qsvm", "--csv", str(dataset),
        "--qsvm-scalers", "minmax", "--output-root", str(tmp_path), "--fail-fast",
    ])
    monkeypatch.setattr(
        run_benchmarks, "run_streaming", lambda *args: (1, None, "failed", 0.0),
    )

    with pytest.raises(SystemExit, match=r"model command\(s\) failed"):
        run_benchmarks.main()

    with (tmp_path / "benchmark_01" / "benchmark_summary.csv").open() as handle:
        records = list(csv.DictReader(handle))
    assert [row["status"] for row in records] == ["failed"]


if __name__ == "__main__":
    unittest.main()
