
"""
=========================================================
SEM-EDGE-X Version 2.0
Resource Allocator (v2 - Semantic Aware Dynamic)
=========================================================
Implements adaptive resource allocation using:
- Bayesian confidence
- Uncertainty penalty
- Continuous allocation scoring
- Edge-aware scheduling logic
"""

import pandas as pd
import numpy as np
from pathlib import Path


class ResourceAllocator:

    def __init__(self):

        self.project = Path("/content/drive/MyDrive/SEM-EDGE-X")
        self.output = self.project / "outputs"

        # simulated edge capacity
        self.total_capacity = 1.0

    # ----------------------------------------------------

    def compute_dynamic_score(self, bayes_score, uncertainty):

        # core idea:
        # high confidence + low uncertainty → high allocation

        return bayes_score * (1 - uncertainty)

    # ----------------------------------------------------

    def compute_pressure(self, score, max_score):

        return score / (max_score + 1e-6)

    # ----------------------------------------------------

    def schedule_decision(self, pressure):

        if pressure >= 0.75:
            return "DELAYED"
        elif pressure >= 0.45:
            return "SCHEDULED"
        else:
            return "PRIORITY_EXECUTION"

    # ----------------------------------------------------

    def process(self, file_name):

        path = self.output / file_name
        df = pd.read_csv(path)

        print("=" * 60)
        print("Processing :", file_name)
        print("=" * 60)

        dyn_scores = []

        # compute dynamic allocation score
        for b, u in zip(df["bayesian_score"], df["uncertainty"]):

            dyn = self.compute_dynamic_score(b, u)
            dyn_scores.append(dyn)

        df["dynamic_score"] = dyn_scores

        max_score = max(dyn_scores)

        pressures = []
        schedules = []

        for s in dyn_scores:

            p = self.compute_pressure(s, max_score)
            pressures.append(p)

            schedules.append(self.schedule_decision(p))

        df["pressure"] = pressures
        df["schedule"] = schedules

        out_file = file_name.replace("_bayesian_v3", "_allocation_v2")
        save_path = self.output / out_file

        df.to_csv(save_path, index=False)

        print("Saved :", save_path)
        print()

        print(df.head())

        print()

        print("Scheduling Summary")
        print(df["schedule"].value_counts())

        print()

        print("Dynamic Score Stats")
        print(df["dynamic_score"].describe())

    # ----------------------------------------------------

    def run(self):

        self.process("kitti_bayesian_v3.csv")
        print()
        self.process("uavdt_bayesian_v3.csv")


if __name__ == "__main__":

    ResourceAllocator().run()
