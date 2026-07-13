
"""
=========================================================
SEM-EDGE-X Version 2.0
Semantic Router Module (v2 - Adaptive Routing)
=========================================================
Fixes threshold collapse using percentile-based routing.
"""

import pandas as pd
import numpy as np
from pathlib import Path


class SemanticRouter:

    def __init__(self):

        self.project = Path("/content/drive/MyDrive/SEM-EDGE-X")
        self.output = self.project / "outputs"

    # ----------------------------------------------------

    def route_score(self, bayes, uncertainty, dynamic):

        return (0.45 * bayes) + (0.35 * dynamic) + (0.20 * (1 - uncertainty))

    # ----------------------------------------------------

    def assign_node(self, score, t1, t2):

        if score >= t1:
            return "EDGE_A (HIGH PERFORMANCE NODE)"

        elif score >= t2:
            return "EDGE_B (STANDARD NODE)"

        else:
            return "EDGE_C (LOW PRIORITY NODE)"

    # ----------------------------------------------------

    def process(self, file_name):

        path = self.output / file_name
        df = pd.read_csv(path)

        print("=" * 60)
        print("Processing :", file_name)
        print("=" * 60)

        scores = []

        for b, u, d in zip(
            df["bayesian_score"],
            df["uncertainty"],
            df["dynamic_score"]
        ):
            scores.append(self.route_score(b, u, d))

        df["routing_score"] = scores

        # ------------------------------------------------
        # ADAPTIVE THRESHOLDS (KEY FIX)
        # ------------------------------------------------

        t1 = np.percentile(scores, 70)  # EDGE_A threshold
        t2 = np.percentile(scores, 40)  # EDGE_B threshold

        nodes = []
        actions = []

        for s in scores:

            node = self.assign_node(s, t1, t2)
            nodes.append(node)

            if "HIGH PERFORMANCE" in node:
                actions.append("IMMEDIATE_PROCESSING")
            elif "STANDARD" in node:
                actions.append("NORMAL_QUEUE")
            else:
                actions.append("DEFERRED_PROCESSING")

        df["assigned_node"] = nodes
        df["action"] = actions

        out_file = file_name.replace("_allocation_v2", "_routed_v2")
        save_path = self.output / out_file

        df.to_csv(save_path, index=False)

        print("Saved :", save_path)
        print()

        print(df[["routing_score", "assigned_node", "action"]].head())

        print()

        print("Routing Summary")
        print(df["assigned_node"].value_counts())

        print()

        print("Thresholds used:")
        print("EDGE_A >=", t1)
        print("EDGE_B >=", t2)

        print()

        print("Action Summary")
        print(df["action"].value_counts())

    # ----------------------------------------------------

    def run(self):

        self.process("kitti_allocation_v2.csv")
        print()
        self.process("uavdt_allocation_v2.csv")


if __name__ == "__main__":

    SemanticRouter().run()
