
"""
=========================================================
SEM-EDGE-X Version 3.1
Adaptive Semantic Cold-Start Fusion (ACSF)
=========================================================
Uses:
    ✓ Softmax Attention
    ✓ Dynamic Alpha
    ✓ Weighted Memory Fusion
    ✓ Automatic Fusion Report
=========================================================
"""

import numpy as np
import pandas as pd
from pathlib import Path


class AdaptiveSemanticFusion:

    def __init__(self, beta=10):

        self.beta = beta

        self.project = Path("/content/drive/MyDrive/SEM-EDGE-X")

        self.report_path = (
            self.project /
            "outputs" /
            "results" /
            "fusion_report.csv"
        )

        print("="*60)
        print("Adaptive Semantic Fusion Initialized")
        print("="*60)
        print("Attention Temperature :", self.beta)

    # ---------------------------------------------------------

    def softmax_attention(self, similarities):

        similarities = np.array(similarities, dtype=float)

        similarities = similarities - np.max(similarities)

        exp = np.exp(self.beta * similarities)

        return exp / np.sum(exp)

    # ---------------------------------------------------------

    def weighted_memory_vector(self, retrieved):

        similarities = retrieved["similarity"].values

        weights = self.softmax_attention(similarities)

        vectors = retrieved[
            [
                "mean",
                "std",
                "gradient",
                "edge",
                "laplacian",
                "entropy"
            ]
        ].values

        memory_vector = np.average(
            vectors,
            axis=0,
            weights=weights
        )

        return memory_vector, weights, similarities

    # ---------------------------------------------------------

    def dynamic_alpha(self, similarities):

        avg_similarity = float(np.mean(similarities))

        if avg_similarity >= 0.95:

            alpha = 0.30

        elif avg_similarity >= 0.85:

            alpha = 0.45

        elif avg_similarity >= 0.70:

            alpha = 0.60

        else:

            alpha = 0.80

        return alpha, avg_similarity

    # ---------------------------------------------------------

    def fuse(self, current_vector, memory_vector, alpha):

        current_vector = np.array(current_vector)

        memory_vector = np.array(memory_vector)

        fused = (

            alpha * current_vector +

            (1-alpha) * memory_vector

        )

        return fused

    # ---------------------------------------------------------

    def save_report(
            self,
            retrieved,
            weights,
            similarities,
            alpha):

        report = retrieved.copy()

        report["attention_weight"] = weights

        report["dynamic_alpha"] = alpha

        report.to_csv(
            self.report_path,
            index=False
        )

        print()
        print("Fusion Report Saved")
        print(self.report_path)
