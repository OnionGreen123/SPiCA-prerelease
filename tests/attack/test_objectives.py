import unittest

import torch

from vidar_attack.objectives import FeatureTargetBank


class FeatureTargetBankTests(unittest.TestCase):
    def test_reference_to_target_gap_makes_clean_baseline_one(self):
        target = {"site": torch.tensor([2.0, 4.0])}
        clean = {"site": torch.tensor([1.0, 2.0])}
        bank = FeatureTargetBank.freeze(
            target,
            clean_reference=clean,
            normalizer_mode="reference_to_target_gap",
        )
        self.assertAlmostEqual(float(bank.loss(clean)), 1.0)
        self.assertAlmostEqual(float(bank.loss(target)), 0.0)
        self.assertEqual(
            bank.metadata["normalizer_mode"], "reference_to_target_gap"
        )

    def test_reference_energy_remains_the_compatible_default(self):
        target = {"site": torch.tensor([2.0, 4.0])}
        clean = {"site": torch.tensor([1.0, 2.0])}
        bank = FeatureTargetBank.freeze(target, clean_reference=clean)
        expected = torch.mean((clean["site"] - target["site"]) ** 2) / torch.mean(
            clean["site"] ** 2
        )
        self.assertAlmostEqual(float(bank.loss(clean)), float(expected))
        self.assertEqual(bank.metadata["normalizer_mode"], "reference_energy")

    def test_unknown_normalizer_mode_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown normalizer mode"):
            FeatureTargetBank.freeze(
                {"site": torch.ones(1)},
                normalizer_mode="not-a-mode",
            )


if __name__ == "__main__":
    unittest.main()
