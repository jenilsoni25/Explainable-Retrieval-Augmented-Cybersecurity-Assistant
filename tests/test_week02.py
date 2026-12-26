"""Self-contained Week 02 tests; do not require full NSL-KDD CSVs."""
import unittest

import numpy as np
import pandas as pd
from scipy import sparse

from src.week02_preprocessing import (
    BINARY, CATEGORICAL, CONTINUOUS, EXCLUDED, FEATURES,
    input_features, make_preprocessor, transform_to_csr, validate_input,
)


def sample_frame(services, families):
    n = len(services)
    frame = pd.DataFrame({feature: [1.0] * n for feature in FEATURES})
    for binary in BINARY:
        frame[binary] = 0
    frame['protocol_type'] = ['tcp'] * n
    frame['service'] = services
    frame['flag'] = ['SF'] * n
    frame['duration'] = list(range(1, n + 1))
    frame['attack_family'] = families
    frame['attack_name'] = ['normal' if x == 'Normal' else 'neptune' for x in families]
    frame['binary_label'] = ['Benign' if x == 'Normal' else 'Attack' for x in families]
    frame['difficulty_level'] = [1] * n
    return frame


class TestWeek02(unittest.TestCase):
    def setUp(self):
        self.train = sample_frame(['http', 'ftp', 'http', 'ftp'], ['Normal', 'DoS', 'Normal', 'DoS'])
        self.test = sample_frame(['unknown_service', 'http'], ['DoS', 'Normal'])

    def test_schema_and_labels(self):
        validate_input(self.train, 'train', enforce_rows=False)
        validate_input(self.test, 'test', enforce_rows=False)

    def test_schema_rejects_extra_and_missing(self):
        with self.assertRaisesRegex(ValueError, 'schema mismatch'):
            validate_input(self.train.assign(record_id=range(4)), 'train', enforce_rows=False)
        with self.assertRaisesRegex(ValueError, 'schema mismatch'):
            validate_input(self.train.drop(columns=['src_bytes']), 'train', enforce_rows=False)

    def test_conflicting_label_rejected(self):
        wrong = self.train.copy()
        wrong.loc[0, 'binary_label'] = 'Attack'
        with self.assertRaisesRegex(ValueError, 'contradicts'):
            validate_input(wrong, 'train', enforce_rows=False)

    def test_unknown_category_and_aligned_columns(self):
        pp = make_preprocessor()
        train_matrix = sparse.csr_matrix(pp.fit_transform(input_features(self.train)))
        test_matrix = transform_to_csr(pp, self.test)
        self.assertEqual(train_matrix.shape[1], test_matrix.shape[1])
        self.assertEqual(test_matrix.shape[0], 2)
        names = list(pp.get_feature_names_out())
        service_indices = [i for i, name in enumerate(names) if name.startswith('cat__service_')]
        self.assertGreater(len(service_indices), 0)
        self.assertEqual(test_matrix[0, service_indices].sum(), 0)
        self.assertEqual(test_matrix[1, service_indices].sum(), 1)
        for bad in EXCLUDED:
            self.assertTrue(all(bad not in name for name in names))


    def test_incorrect_attack_family_mapping_rejected(self):
        wrong = self.train.copy()

        # Neptune is a DoS attack, not a Probe attack.
        wrong.loc[1, 'attack_family'] = 'Probe'

        with self.assertRaisesRegex(
            ValueError, 'attack_name and attack_family mapping mismatch'
        ):
            validate_input(wrong, 'train', enforce_rows=False)



    def test_training_scaler_does_not_refit_on_test(self):
        pp = make_preprocessor()
        pp.fit(input_features(self.train))
        baseline = pp.named_transformers_['num'].scale_.copy()
        shifted = self.test.copy()
        shifted['duration'] = [100000.0, 200000.0]
        _ = transform_to_csr(pp, shifted)
        np.testing.assert_array_equal(baseline, pp.named_transformers_['num'].scale_)
        self.assertEqual(len(CATEGORICAL), 3)
        self.assertEqual(len(CONTINUOUS), 33)
        self.assertEqual(len(BINARY), 5)


if __name__ == '__main__':
    unittest.main()
