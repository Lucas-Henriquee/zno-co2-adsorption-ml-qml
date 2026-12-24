"""zno_md_300k_d3_extra.yaml changes only seeds with respect to zno_md_300k_d3.yaml."""

import unittest
from pathlib import Path

import yaml

CONFIGS = Path(__file__).resolve().parents[1] / "configs/simulations"


class Md300kD3ExtraConfigTests(unittest.TestCase):
    def test_only_seeds_differs_from_the_reference(self):
        reference = yaml.safe_load((CONFIGS / "zno_md_300k_d3.yaml").read_text())
        config = yaml.safe_load((CONFIGS / "zno_md_300k_d3_extra.yaml").read_text())
        for item in (reference, config):
            item.pop("project")
        self.assertEqual(reference["methods"]["md"].pop("seeds"), [4567, 5678, 6789])
        self.assertEqual(config["methods"]["md"].pop("seeds"), [1234, 2345, 3456])
        self.assertEqual(config, reference)


if __name__ == "__main__":
    unittest.main()
