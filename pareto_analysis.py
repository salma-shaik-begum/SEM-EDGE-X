
"""
=========================================================
SEM-EDGE-X Version 1.0
Pareto Optimality Analysis
=========================================================
Determines Pareto-optimal (framework, density) points across
the four evaluated objectives: minimize latency, minimize
energy, maximize throughput, maximize semantic accuracy.

A point is Pareto-dominated if another point is at least as
good on all four objectives and strictly better on at least one.
Non-dominated points form the Pareto frontier.
=========================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


class ParetoAnalysis:

    def __init__(self):
        self.project = Path("/content/drive/MyDrive/SEM-EDGE-X")
        self.tables_dir = self.project / "tables"
        self.figures_dir = self.project / "outputs" / "figures"

    # ----------------------------------------------------
    def dominates(self, a, b):
        """True if point a dominates point b (better-or-equal on all,
        strictly better on at least one). a, b = (latency, energy,
        -throughput, -accuracy) so that LOWER is always better."""
        better_or_equal = all(a[i] <= b[i] for i in range(len(a)))
        strictly_better = any(a[i] < b[i] for i in range(len(a)))
        return better_or_equal and strictly_better

    # ----------------------------------------------------
    def pareto_front(self, df):
        points = df[["latency_ms", "energy_mj", "throughput_bps", "semantic_accuracy"]].copy()
        # Convert to a "lower is better" objective space
        obj = np.column_stack([
            points["latency_ms"].values,
            points["energy_mj"].values,
            -points["throughput_bps"].values,
            -points["semantic_accuracy"].values,
        ])

        n = len(obj)
        is_pareto = np.ones(n, dtype=bool)

        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                if self.dominates(obj[j], obj[i]):
                    is_pareto[i] = False
                    break

        return is_pareto

    # ----------------------------------------------------
    def process(self, dataset_name):

        print("=" * 60)
        print("Pareto Analysis :", dataset_name)
        print("=" * 60)

        path = self.tables_dir / f"master_comparison_{dataset_name.lower()}.csv"
        df = pd.read_csv(path)

        # master_comparison csv is stored wide by framework; reload from
        # the underlying long-format source if available, else reconstruct
        # from network_summary + baseline_summary directly
        results_dir = self.project / "outputs" / "results"

        sem_df = pd.read_csv(results_dir / f"network_summary_{dataset_name.lower()}.csv")
        sem_long = pd.DataFrame({
            "framework": "SEM-EDGE-X",
            "density": sem_df["density"],
            "latency_ms": sem_df["sem_latency_ms"],
            "energy_mj": sem_df["sem_energy_mj"],
            "throughput_bps": sem_df["sem_throughput_bps"],
            "semantic_accuracy": sem_df["semantic_accuracy"],
        })

        base_df = pd.read_csv(results_dir / f"baseline_summary_{dataset_name.lower()}.csv")

        combined = pd.concat([sem_long, base_df[["framework", "density", "latency_ms",
                                                    "energy_mj", "throughput_bps",
                                                    "semantic_accuracy"]]], ignore_index=True)

        combined["is_pareto_optimal"] = self.pareto_front(combined)
        combined["dataset"] = dataset_name

        save_path = self.tables_dir / f"pareto_analysis_{dataset_name.lower()}.csv"
        combined.to_csv(save_path, index=False)

        pareto_points = combined[combined["is_pareto_optimal"]]

        print()
        print(f"Total points evaluated : {len(combined)}")
        print(f"Pareto-optimal points  : {len(pareto_points)}")
        print()
        print("Pareto-optimal (framework, density) pairs:")
        print(pareto_points[["framework", "density", "latency_ms", "energy_mj",
                              "throughput_bps", "semantic_accuracy"]].to_string(index=False))

        sem_edge_pareto_count = len(pareto_points[pareto_points["framework"] == "SEM-EDGE-X"])
        sem_edge_total = len(combined[combined["framework"] == "SEM-EDGE-X"])
        print()
        print(f"SEM-EDGE-X: {sem_edge_pareto_count}/{sem_edge_total} density levels are Pareto-optimal")

        # ---- Figure: energy vs accuracy, Pareto points highlighted ----
        fig, ax = plt.subplots(figsize=(8, 6))

        for fw in combined["framework"].unique():
            subset = combined[combined["framework"] == fw]
            marker = "*" if fw == "SEM-EDGE-X" else "o"
            size = 200 if fw == "SEM-EDGE-X" else 80
            ax.scatter(subset["energy_mj"], subset["semantic_accuracy"],
                       label=fw, marker=marker, s=size, alpha=0.7)

        pareto_subset = combined[combined["is_pareto_optimal"]]
        ax.scatter(pareto_subset["energy_mj"], pareto_subset["semantic_accuracy"],
                   facecolors="none", edgecolors="black", s=300, linewidths=2,
                   label="Pareto-optimal")

        ax.set_xlabel("Energy (mJ)")
        ax.set_ylabel("Semantic Accuracy")
        ax.set_xscale("log")
        ax.set_title(f"Pareto Frontier: Energy vs. Semantic Accuracy — {dataset_name}")
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        fig_path = self.figures_dir / f"fig_pareto_{dataset_name.lower()}.png"
        plt.savefig(fig_path, dpi=150)
        plt.close()

        print()
        print("Saved :", save_path)
        print("Saved figure :", fig_path)

        return combined

    # ----------------------------------------------------
    def run(self):
        kitti_result = self.process("KITTI")
        print()
        uavdt_result = self.process("UAVDT")

        combined = pd.concat([kitti_result, uavdt_result], ignore_index=True)
        combined_path = self.tables_dir / "pareto_analysis_combined.csv"
        combined.to_csv(combined_path, index=False)
        print()
        print("Saved combined :", combined_path)


if __name__ == "__main__":
    ParetoAnalysis().run()
