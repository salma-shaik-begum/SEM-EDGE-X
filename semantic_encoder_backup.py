
"""
=========================================================
SEM-EDGE-X Version 2.0
Semantic Encoder
=========================================================
Encodes extracted semantic features into normalized
semantic vectors with importance scores.
"""

import pandas as pd
import numpy as np
from pathlib import Path


class SemanticEncoder:

    def __init__(self):

        self.project = Path("/content/drive/MyDrive/SEM-EDGE-X")

        self.output = self.project / "outputs"

    # ----------------------------------------------------

    def normalize(self, column):

        minimum = column.min()
        maximum = column.max()

        if maximum == minimum:
            return np.zeros(len(column))

        return (column - minimum) / (maximum - minimum)

    # ----------------------------------------------------

    def semantic_score(self, df):

        # Normalize each feature

        df["mean_n"] = self.normalize(df["mean"])
        df["std_n"] = self.normalize(df["std"])
        df["gradient_n"] = self.normalize(df["gradient"])
        df["edge_n"] = self.normalize(df["edge_pixels"])
        df["laplacian_n"] = self.normalize(df["laplacian"])
        df["entropy_n"] = self.normalize(df["entropy"])

        # Semantic Importance Score (weighted)

        df["semantic_score"] = (
            0.15 * df["mean_n"] +
            0.15 * df["std_n"] +
            0.25 * df["gradient_n"] +
            0.20 * df["edge_n"] +
            0.15 * df["laplacian_n"] +
            0.10 * df["entropy_n"]
        )

        return df

    # ----------------------------------------------------

    def priority(self, score):

        if score >= 0.70:
            return "HIGH"

        elif score >= 0.40:
            return "MEDIUM"

        else:
            return "LOW"

    # ----------------------------------------------------

    def process(self, filename):

        path = self.output / filename

        df = pd.read_csv(path)

        print("=" * 60)
        print("Processing :", filename)
        print("=" * 60)

        df = self.semantic_score(df)

        df["priority"] = df["semantic_score"].apply(
            self.priority
        )

        encoded = df[
            [
                "image",
                "semantic_score",
                "priority",
                "mean_n",
                "std_n",
                "gradient_n",
                "edge_n",
                "laplacian_n",
                "entropy_n"
            ]
        ]

        output_name = filename.replace(
            "_features",
            "_encoded"
        )

        save_path = self.output / output_name

        encoded.to_csv(save_path, index=False)

        print("Saved :", save_path)
        print()

        print(encoded.head())

        print()

        print("Priority Distribution")

        print(encoded["priority"].value_counts())

    # ----------------------------------------------------

    def run(self):

        self.process("kitti_semantic_features.csv")

        print()

        self.process("uavdt_semantic_features.csv")


if __name__ == "__main__":

    SemanticEncoder().run()
