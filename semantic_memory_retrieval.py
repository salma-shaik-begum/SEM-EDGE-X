
"""
=========================================================
SEM-EDGE-X Version 3.1
Adaptive Semantic Memory Retrieval (ASMR)
=========================================================
Retrieves Top-K semantic memories using cosine similarity.
=========================================================
"""

import numpy as np
import pandas as pd


class SemanticMemoryRetrieval:

    def __init__(self, memory_dataframe):

        self.memory = memory_dataframe.copy()

        print("="*60)
        print("Adaptive Semantic Memory Retrieval Initialized")
        print("Memory Records :", len(self.memory))
        print("="*60)

    # ---------------------------------------------------------

    def cosine_similarity(self, vector1, vector2):

        vector1 = np.array(vector1, dtype=float)
        vector2 = np.array(vector2, dtype=float)

        denominator = (
            np.linalg.norm(vector1) *
            np.linalg.norm(vector2)
        )

        if denominator == 0:
            return 0.0

        return float(
            np.dot(vector1, vector2) / denominator
        )

    # ---------------------------------------------------------

    def retrieve(self, current_vector, k=3):

        if len(self.memory) == 0:

            return pd.DataFrame()

        similarities = []

        for _, row in self.memory.iterrows():

            memory_vector = [

                row["mean"],
                row["std"],
                row["gradient"],
                row["edge"],
                row["laplacian"],
                row["entropy"]

            ]

            similarity = self.cosine_similarity(
                current_vector,
                memory_vector
            )

            similarities.append(similarity)

        results = self.memory.copy()

        results["similarity"] = similarities

        results = results.sort_values(
            by="similarity",
            ascending=False
        )

        results = results.head(k).reset_index(drop=True)

        return results

    # ---------------------------------------------------------

    def retrieval_statistics(self, retrieved):

        if len(retrieved) == 0:

            return {}

        stats = {

            "Retrieved Memories": len(retrieved),

            "Average Similarity":
                retrieved["similarity"].mean(),

            "Maximum Similarity":
                retrieved["similarity"].max(),

            "Minimum Similarity":
                retrieved["similarity"].min()

        }

        return stats
