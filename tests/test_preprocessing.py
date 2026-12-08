import unittest

import pandas as pd

from services.preprocessing import (
    add_one_hot_columns,
    add_ordinal_column,
    add_binary_columns,
    target_encode_splits,
    convert_feature_type,
    preview_scaling,
    scale_data_splits,
)


class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({
            "category": ["low", "medium", "high", None],
            "amount": [1.0, 2.0, 3.0, 4.0],
        })

    def test_one_hot_replaces_source_by_default_and_preserves_original_frame(self):
        result = add_one_hot_columns(self.frame, "category", drop_first=False)
        self.assertNotIn("category", result["dataframe"].columns)
        self.assertGreater(len(result["new_columns"]), 0)
        self.assertIn("category__nan", result["new_columns"])
        self.assertEqual(result["dataframe"].loc[0, "category__low"], 1)
        self.assertEqual(self.frame.columns.tolist(), ["category", "amount"])

    def test_one_hot_can_keep_source_and_respects_100_feature_limit(self):
        result = add_one_hot_columns(self.frame, "category", drop_first=False, drop_source=False)
        self.assertIn("category", result["dataframe"].columns)
        frame = pd.DataFrame({"category": [f"v{i}" for i in range(101)]})
        with self.assertRaisesRegex(ValueError, "при ограничении 100"):
            add_one_hot_columns(frame, "category", drop_first=False)

    def test_ordinal_encoding_requires_explicit_complete_order(self):
        result = add_ordinal_column(self.frame, "category", ["low", "medium", "high"])
        self.assertNotIn("category", result["dataframe"].columns)
        self.assertEqual(result["dataframe"].loc[0, "category__ordinal"], 0)
        self.assertEqual(result["dataframe"].loc[2, "category__ordinal"], 2)
        self.assertTrue(pd.isna(result["dataframe"].loc[3, "category__ordinal"]))
        with self.assertRaisesRegex(ValueError, "должен содержать все категории"):
            add_ordinal_column(self.frame, "category", ["low", "medium"])


    def test_binary_encoding_uses_minimum_number_of_bits_and_replaces_source(self):
        frame = pd.DataFrame({"category": ["a", "b", "c", "d", None], "amount": [1, 2, 3, 4, 5]})
        result = add_binary_columns(frame, "category")
        self.assertNotIn("category", result["dataframe"].columns)
        self.assertEqual(len(result["new_columns"]), 3)
        self.assertEqual(result["bit_count"], 3)
        self.assertTrue(all(result["dataframe"][name].isin([0, 1]).all() for name in result["new_columns"]))
        self.assertEqual(result["category_count"], 5)

    def test_target_encoding_uses_oof_for_train_and_train_mapping_for_validation_test(self):
        train = pd.DataFrame({"category": ["a"] * 10 + ["b"] * 10, "target": list(range(10)) + list(range(100, 110))})
        validation = pd.DataFrame({"category": ["a", "unseen"], "target": [9999, -9999]})
        test = pd.DataFrame({"category": ["b", None], "target": [8888, -8888]})
        result = target_encode_splits(
            train, validation, test, "category", "target", smoothing=1.0,
            min_samples_leaf=1, n_splits=5, random_state=7, drop_source=True,
        )
        self.assertNotIn("category", result["train"].columns)
        self.assertIn("category__target_encoded", result["train"].columns)
        self.assertEqual(len(result["train"]), len(train))
        self.assertAlmostEqual(float(result["validation"].loc[0, "category__target_encoded"]), result["mapping"]["a"])
        self.assertAlmostEqual(float(result["validation"].loc[1, "category__target_encoded"]), result["global_mean"])
        self.assertAlmostEqual(float(result["test"].loc[0, "category__target_encoded"]), result["mapping"]["b"])
        self.assertTrue(pd.api.types.is_float_dtype(result["train"]["category__target_encoded"].dtype))
        self.assertEqual(result["folds"], 5)

    def test_type_conversion_creates_new_column_without_mutating_source(self):
        frame = pd.DataFrame({"amount_text": ["10", "20", None]})
        result = convert_feature_type(frame, "amount_text", "Числовой", "amount_numeric")
        self.assertTrue(pd.api.types.is_numeric_dtype(result["dataframe"]["amount_numeric"].dtype))
        self.assertEqual(result["dataframe"].loc[1, "amount_numeric"], 20)
        self.assertEqual(frame["amount_text"].loc[1], "20")

    def test_scaling_preview_does_not_change_source(self):
        before = self.frame.copy(deep=True)
        preview = preview_scaling(self.frame, ["amount"], "StandardScaler", preview_rows=3)
        self.assertAlmostEqual(float(preview["amount"].mean()), 0.0, places=7)
        pd.testing.assert_frame_equal(self.frame, before)


    def test_scaling_integer_columns_returns_float_values_without_dtype_loss(self):
        train = pd.DataFrame({"x": [1, 2, 3]})
        validation = pd.DataFrame({"x": [4]})
        test = pd.DataFrame({"x": [5]})
        train_scaled, validation_scaled, test_scaled, _ = scale_data_splits(
            train, validation, test, ["x"], "MinMaxScaler"
        )
        self.assertTrue(pd.api.types.is_float_dtype(train_scaled["x"].dtype))
        self.assertAlmostEqual(float(validation_scaled["x"].iloc[0]), 1.5)
        self.assertAlmostEqual(float(test_scaled["x"].iloc[0]), 2.0)

    def test_scaler_is_fitted_only_on_training_partition(self):
        train = pd.DataFrame({"x": [0.0, 2.0]})
        validation = pd.DataFrame({"x": [100.0]})
        test = pd.DataFrame({"x": [200.0]})
        train_scaled, validation_scaled, test_scaled, scaler = scale_data_splits(
            train, validation, test, ["x"], "StandardScaler"
        )
        self.assertAlmostEqual(float(train_scaled["x"].mean()), 0.0, places=7)
        self.assertAlmostEqual(float(scaler.mean_[0]), 1.0, places=7)
        self.assertGreater(float(validation_scaled["x"].iloc[0]), 50.0)
        self.assertGreater(float(test_scaled["x"].iloc[0]), float(validation_scaled["x"].iloc[0]))


if __name__ == "__main__":
    unittest.main()
