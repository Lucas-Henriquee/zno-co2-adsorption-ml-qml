"""zno_md_300k_friction_high.yaml changes only friction_per_fs with respect to zno_md_300k_extra.yaml."""

import unittest
from pathlib import Path

import yaml

CONFIGS = Path(__file__).resolve().parents[1] / "configs/simulations"


class Md300kFrictionHighConfigTests(unittest.TestCase):
    def test_only_friction_per_fs_differs_from_the_reference(self):
        reference = yaml.safe_load((CONFIGS / "zno_md_300k_extra.yaml").read_text())
        config = yaml.safe_load((CONFIGS / "zno_md_300k_friction_high.yaml").read_text())
        for item in (reference, config):
            item.pop("project")
        self.assertEqual(reference["methods"]["md"].pop("friction_per_fs"), 0.01)
        self.assertEqual(config["methods"]["md"].pop("friction_per_fs"), 0.1)
        self.assertEqual(config, reference)


if __name__ == "__main__":
    unittest.main()
