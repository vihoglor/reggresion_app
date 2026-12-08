import unittest

import pandas as pd

from services.data_analysis import (
    available_missing_methods,
    correlation_matrix,
    correlation_recommendations,
    duplicate_rows,
    missing_values_summary,
    preview_missing_operation,
    remove_duplicate_rows,
)


class DataAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.dataframe = pd.DataFrame({
            "amount": [10.0, 12.0, None, 14.0, 100.0, 12.0],
            "category": ["a", "b", "a", None, "b", "b"],
            "target": [20.0, 24.0, 26.0, 28.0, 200.0, 24.0],
        })

    def test_missing_summary_and_median_preview_do_not_mutate_source(self):
        summary = missing_values_summary(self.dataframe)
        self.assertEqual([row["feature"] for row in summary], ["amount", "category"])
        self.assertEqual(available_missing_methods(self.dataframe, ["amount"])[0], "Удалить строки")
        preview = preview_missing_operation(self.dataframe, ["amount"], "Заполнить медианой")
        self.assertEqual(preview["remaining_missing"], 0)
        self.assertTrue(pd.isna(self.dataframe.loc[2, "amount"]))
        self.assertEqual(preview["filled_values"], 1)

    def test_missing_deletion_counts_rows_with_any_selected_missing(self):
        preview = preview_missing_operation(self.dataframe, ["amount", "category"], "Удалить строки")
        self.assertEqual(preview["removed_rows"], 2)
        self.assertEqual(preview["row_count_after"], 4)

    def test_categorical_fill_supports_category_dtype_and_custom_value(self):
        frame = pd.DataFrame({"kind": pd.Series(["x", None, "y"], dtype="category")})
        unknown = preview_missing_operation(frame, ["kind"], "Заполнить категорией «Неизвестно»")
        custom = preview_missing_operation(frame, ["kind"], "Заполнить заданной категорией", "прочее")
        self.assertEqual(unknown["dataframe"].loc[1, "kind"], "Неизвестно")
        self.assertEqual(custom["dataframe"].loc[1, "kind"], "прочее")
        self.assertTrue(pd.isna(frame.loc[1, "kind"]))

    def test_numeric_fill_by_mean_and_custom_number(self):
        frame = pd.DataFrame({"value": [2.0, None, 4.0]})
        mean_result = preview_missing_operation(frame, ["value"], "Заполнить средним")
        custom_result = preview_missing_operation(frame, ["value"], "Заполнить заданным числом", 7)
        self.assertEqual(mean_result["dataframe"].loc[1, "value"], 3.0)
        self.assertEqual(custom_result["dataframe"].loc[1, "value"], 7.0)

    def test_duplicate_rows_are_detected_and_removed_without_source_mutation(self):
        frame = pd.DataFrame({"x": [1, 2, 2, 3], "y": ["a", "b", "b", "c"]})
        duplicates = duplicate_rows(frame)
        self.assertEqual(len(duplicates), 1)
        result = remove_duplicate_rows(frame)
        self.assertEqual(result["duplicate_count"], 1)
        self.assertEqual(len(result["dataframe"]), 3)
        self.assertEqual(len(frame), 4)


    def test_correlation_recommendations_rank_target_links_and_flag_multicollinearity(self):
        corr = pd.DataFrame(
            [[1.0, 0.9, 0.7], [0.9, 1.0, 0.2], [0.7, 0.2, 1.0]],
            index=["x1", "x2", "target"], columns=["x1", "x2", "target"],
        )
        recommendations = correlation_recommendations(corr, "target")
        self.assertEqual(recommendations[0]["feature"], "x1")
        self.assertIn("мультиколлинеарность", recommendations[0]["reason"])
        self.assertEqual(recommendations[0]["recommendation"], "Кандидат; проверить мультиколлинеарность")

    def test_correlation_matrix_supports_pearson_and_spearman(self):
        pearson = correlation_matrix(self.dataframe, "pearson")
        spearman = correlation_matrix(self.dataframe, "spearman")
        self.assertIn("target", pearson.columns)
        self.assertIn("amount", spearman.index)
        with self.assertRaises(ValueError):
            correlation_matrix(self.dataframe, "kendall")


if __name__ == "__main__":
    unittest.main()
