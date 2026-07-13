
"""
=========================================================
SEM-EDGE-X Version 3.1 (FIXED)
Bayesian Priority Module
=========================================================
Proper Bayesian inference with dataset-aware prior,
Gaussian likelihood, and calibrated decision boundaries.

FIX: now reads "enhanced_semantic_score" (the fused output
of the Cold Start Manager) instead of the old, no-longer-
produced "semantic_score" column.
=========================================================
"""

import pandas as pd
import numpy as np
from pathlib import Path


class BayesianPriority:

    def __init__(self):

        self.project = Path("/content/drive/MyDrive/SEM-EDGE-X")
        self.output = self.project / "outputs"

    # ----------------------------------------------------
    def compute_prior(self, scores):

        mean = np.mean(scores)
        std = np.std(scores) + 1e-6

        return mean, std

    # ----------------------------------------------------
    def likelihood(self, x, mean, std):

        return np.exp(-((x - mean) ** 2) / (2 * std ** 2))

    # ----------------------------------------------------
    def posterior(self, likelihood, prior_prob):

        evidence = likelihood + prior_prob + 1e-6

        return (likelihood * prior_prob) / evidence

    # ----------------------------------------------------
    def uncertainty(self, x, mean, std):

        z = abs(x - mean) / (std + 1e-6)

        return min(1.0, z / 3.0)

    # ----------------------------------------------------
    def decide_priority(self, score):

        if score >= 0.62:
            return "HIGH"
        elif score >= 0.38:
            return "MEDIUM"
        return "LOW"

    # ----------------------------------------------------
    def process(self, file_name):

        path = self.output / file_name
        df = pd.read_csv(path)

        print("=" * 60)
        print("Processing :", file_name)
        print("=" * 60)

        # FIXED: use the enhanced (post-fusion) semantic score
        scores = df["enhanced_semantic_score"].values

        mean, std = self.compute_prior(scores)

        prior = np.clip(mean, 0.2, 0.8)

        post_list = []
        unc_list = []
        final_list = []

        for x in scores:

            lik = self.likelihood(x, mean, std)
            post = self.posterior(lik, prior)
            unc = self.uncertainty(x, mean, std)

            fused = (0.7 * post) + (0.3 * (1 - unc))

            post_list.append(post)
            unc_list.append(unc)
            final_list.append(self.decide_priority(fused))

        # Keep both the original enhanced score AND the bayesian score
        df["semantic_score"] = scores  # for downstream compatibility
        df["bayesian_score"] = post_list
        df["uncertainty"] = unc_list
        df["final_priority"] = final_list

        out_file = file_name.replace("_encoded", "_bayesian_v3")
        save_path = self.output / out_file

        df.to_csv(save_path, index=False)

        print("Saved :", save_path)
        print()
        print(df.head())
        print()
        print("Final Priority Distribution")
        print(df["final_priority"].value_counts())

    # ----------------------------------------------------
    def run(self):

        self.process("kitti_encoded.csv")
        print()
        self.process("uavdt_encoded.csv")


if __name__ == "__main__":

    BayesianPriority().run()
