import contextlib
import csv
import io
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from followup_confounds import length_weights, measurement_features, ridge_predict
from followup_zuco import preflight, job_path, summarize
from followup_zuco_data import BANDS, READERS, atomic_json, digest, jobs, partition, target_key
from v4_independent_audit import score


class ProfessorFollowupsTests(unittest.TestCase):
    def test_mask_and_exact_length_weights(self):
        x = np.array([[[0., 0.], [3., 0.], [0., 0.], [-1., 2.]]])
        scalar, mask, signal = measurement_features(x)
        np.testing.assert_array_equal(scalar[0], [0, 2, 4, 2, 3/8])
        np.testing.assert_array_equal(mask[0], [0, 1, 0, 1, 2/4, 1/4])
        np.testing.assert_array_equal(signal[0], [1, 2])
        sentences = pd.DataFrame({'sentence_id': [1, 2, 3, 4], 'text_words': [5, 5, 5, 6],
                                  'sentiment': [-1, -1, 1, 1]})
        self.assertEqual(length_weights(sentences), {1: .5, 2: .5, 3: 1, 4: 0})

    def test_ridge_uses_training_only(self):
        features = np.array([[0.], [1.], [30.]])
        train = np.array([True, True, False])
        test = ~train
        estimate = ridge_predict(features, np.array([0., 1., 1000.]), train, test)
        other = ridge_predict(features, np.array([0., 1., -1000.]), train, test)
        np.testing.assert_array_equal(estimate, other)
        np.testing.assert_array_equal(ridge_predict(features[:, :0], np.array([0., 1., 0.]), train, test), [.5])

    def test_zuco_preflight_and_verified_report(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            labels_path = root/'labels.csv'
            with labels_path.open('w') as stream:
                writer = csv.writer(stream)
                writer.writerow(['sentence_id', 'sentence', 'sentiment_label'])
                writer.writerows((i, f'sentence{i}', -1 if i < 123 else 1 if i < 263 else 0)
                                 for i in range(400))
            atomic_json(root/'word_eeg_summary.json',
                        dict(measure='TRT', bands=BANDS, n_channels=105, subjects=READERS))
            for r, reader in enumerate(READERS):
                ids = np.delete(np.arange(263), r)
                features = np.full((len(ids), 8, 105), 1., dtype='float32')
                features[:, 0, 0] = 1000*r+ids
                features[ids == 13] = np.nan
                np.savez(root/f'{reader}.npz', sentence_id=ids, label=np.where(ids < 123, -1, 1),
                         offsets=np.arange(len(ids)+1), sample_id=[f'{reader}_{s:04d}' for s in ids],
                         features=features, words=[f'sentence{i}' for i in ids])
            state = preflight(root, labels_path, root/'results')
            _, reader, sentence, ids, group, targets, zero, out, run_hash = state
            self.assertEqual(len(reader), 12*262)
            self.assertEqual(int(zero.sum()), 12)
            for job in jobs():
                fit, val, test = partition(job, reader, sentence, group, zero)
                self.assertEqual(len(set(fit) & set(test)), 0)
                truth = targets[target_key(job)][sentence[test]]
                probabilities = np.eye(2)[truth].tolist()
                atomic_json(job_path(out, job), dict(
                    run_hash=run_hash, job=job, row=test.tolist(), truth=truth.tolist(),
                    reader=[READERS[r] for r in reader[test]], sentence_id=ids[sentence[test]].tolist(),
                    runtime={'tensorflow': 'fixture'}, probabilities=probabilities,
                    probability_hash=digest(probabilities), score=score(truth, probabilities)))
            interim = summarize(state, ('v4', 'v8'))
            self.assertEqual(interim['verified_fits'], 68)
            final = summarize(state)
            self.assertEqual(final['verified_fits'], 140)
            self.assertAlmostEqual(final['v4_real']['mean_reader_seed_macro_f1'], 1.)
            self.assertEqual(final['v4_real_group_0']['n'], final['v8_real_group_0']['n'])
            self.assertEqual(final['v8_real']['n'], 2*len(reader))
            self.assertEqual(final['nonzero_real']['n'], 3*(len(reader)-int(zero.sum())))
