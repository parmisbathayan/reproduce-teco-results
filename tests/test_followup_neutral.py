import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import followup_neutral as neutral


class NeutralTask(unittest.TestCase):
    def test_shuffle_and_imbalance(self):
        polarities = np.repeat([-1, 0, 1], 55)
        true, permuted = neutral.targets(polarities, 45).values()
        np.testing.assert_array_equal(true, polarities != 0)
        for y in [true, permuted]:
            np.testing.assert_array_equal(np.bincount(y), [55, 110])
        other = neutral.targets(polarities, 62)[neutral.TARGETS[1]]
        self.assertFalse(np.array_equal(permuted, other))
        self.assertFalse(np.array_equal(true, permuted))

    def test_majority_and_resume_integrity(self):
        y = np.array([1, 0, 1]); ids = np.array([1, 2, 3])
        probs = [[0, 1]] * 3
        metrics = neutral.measure(y, probs)
        self.assertAlmostEqual(metrics["macro_f1"], 0.4)
        self.assertAlmostEqual(metrics["balanced_accuracy"], 0.5)
        self.assertAlmostEqual(metrics["accuracy"], 2 / 3)
        split = {"test": "ARM", "validation": "EIA"}
        job = dict(split=split, run_sha256="a", sentence_ids=ids.tolist(), labels=y.tolist(),
                   probabilities=probs, metrics=metrics.copy())
        self.assertEqual(metrics, neutral.verify(job, split, y, ids, "a"))
        job["metrics"]["tn"] = 3
        with self.assertRaisesRegex(ValueError, "disagree"):
            neutral.verify(job, split, y, ids, "a")


if __name__ == "__main__":
    unittest.main()
