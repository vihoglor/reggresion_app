import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import unittest
import seaborn as sns

from services.data_analysis import correlation_matrix


class PlottingTests(unittest.TestCase):
    def test_all_visualization_functions_render(self):
        frame = pd.DataFrame({
            "numeric": [1, 2, 3, 4, 5],
            "target": [2, 4, 5, 8, 10],
            "category": ["a", "b", "a", "c", None],
        })
        color = "#3B78C8"
        figures = []

        fig, axis = plt.subplots()
        sns.histplot(x=frame["numeric"], bins=30, color=color, ax=axis)
        figures.append(fig)

        fig, axis = plt.subplots()
        sns.boxplot(y=frame["numeric"], color=color, ax=axis)
        figures.append(fig)

        fig, axis = plt.subplots()
        sns.scatterplot(data=frame, x="numeric", y="target", color=color, ax=axis)
        figures.append(fig)

        plot_data = frame[["category"]].copy()
        plot_data["category"] = plot_data["category"].fillna("(пропуск)").astype(str)
        order = plot_data["category"].value_counts().head(20).index.tolist()
        fig, axis = plt.subplots()
        sns.countplot(data=plot_data, x="category", order=order, color=color, ax=axis)
        figures.append(fig)

        grouped = frame.groupby("category", dropna=False)["target"].mean().sort_values(ascending=False)
        bar_data = pd.DataFrame({"category": grouped.index.astype(str), "target": grouped.values})
        fig, axis = plt.subplots()
        sns.barplot(data=bar_data, x="category", y="target", color=color, ax=axis)
        figures.append(fig)

        fig, axis = plt.subplots()
        sns.lineplot(x=frame["numeric"].index, y=frame["numeric"].values,
                     estimator=None, errorbar=None, color=color, ax=axis)
        figures.append(fig)

        fig, axis = plt.subplots()
        sns.heatmap(correlation_matrix(frame, "pearson"), vmin=-1, vmax=1, ax=axis)
        figures.append(fig)

        self.assertEqual(len(figures), 7)
        for figure in figures:
            plt.close(figure)


if __name__ == "__main__":
    unittest.main()
