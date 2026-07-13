
"""
=========================================================
SEM-EDGE-X Version 1.0
Final Comparison Module
=========================================================
Merges SEM-EDGE-X network metrics with the four baseline
frameworks (Cloud, MEC, DeepSC, AI-Edge) into one master
comparison table, and generates the centerpiece results
figures for the paper:

  - Latency vs Density (all 5 frameworks)
  - Energy vs Density (all 5 frameworks)
  - Throughput vs Density (all 5 frameworks)
  - Semantic Accuracy vs Density (all 5 frameworks)
=========================================================
"""

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


class FinalComparison:

    def __init__(self):

        self.project = Path("/content/drive/MyDrive/SEM-EDGE-X")
        self.results_dir = self.project / "outputs"
        self.figures_dir = self.project / "outputs" / "figures"
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        self.tables_dir = self.project / "tables"
        self.tables_dir.mkdir(parents=True, exist_ok=True)

    # ----------------------------------------------------

    def build_master_table(self, dataset_name):

        # SEM-EDGE-X summary (from network_simulator.py)
        sem_path = self.results_dir / f"network_summary_{dataset_name.lower()}.csv"
        sem_df = pd.read_csv(sem_path)

        sem_master = pd.DataFrame({
            "framework": "SEM-EDGE-X",
            "density": sem_df["density"],
            "latency_ms": sem_df["sem_latency_ms"],
            "energy_mj": sem_df["sem_energy_mj"],
            "throughput_bps": sem_df["sem_throughput_bps"],
            "semantic_accuracy": sem_df["semantic_accuracy"],
            "snr_db": sem_df["sem_snr_db"],
        })

        # Baseline summary (from baselines.py)
        base_path = self.results_dir / f"baseline_summary_{dataset_name.lower()}.csv"
        base_df = pd.read_csv(base_path)

        master = pd.concat([sem_master, base_df], ignore_index=True)
        master["dataset"] = dataset_name

        save_path = self.tables_dir / f"master_comparison_{dataset_name.lower()}.csv"
        master.to_csv(save_path, index=False)

        print("Saved master table :", save_path)

        return master

    # ----------------------------------------------------

    def plot_metric(self, master_df, metric, ylabel, title, dataset_name, log_scale=False):

        plt.figure(figsize=(8, 5))

        frameworks = master_df["framework"].unique()
        markers = ["o", "s", "^", "D", "v"]

        for i, fw in enumerate(frameworks):
            subset = master_df[master_df["framework"] == fw].sort_values("density")
            plt.plot(
                subset["density"], subset[metric],
                marker=markers[i % len(markers)], label=fw, linewidth=2
            )

        plt.xlabel("Node Density (UAV/Vehicular nodes per edge cell)")
        plt.ylabel(ylabel)
        plt.title(f"{title} — {dataset_name}")
        plt.legend()
        plt.grid(True, alpha=0.3)

        if log_scale:
            plt.yscale("log")

        plt.tight_layout()

        fname = f"fig_{metric}_{dataset_name.lower()}.png"
        save_path = self.figures_dir / fname
        plt.savefig(save_path, dpi=150)
        plt.close()

        print("Saved figure :", save_path)

    # ----------------------------------------------------

    def process(self, dataset_name):

        print("=" * 60)
        print("Final Comparison :", dataset_name)
        print("=" * 60)

        master = self.build_master_table(dataset_name)

        print()
        print(master.pivot_table(index="density", columns="framework", values="latency_ms").round(3))

        self.plot_metric(master, "latency_ms", "Latency (ms)", "Latency vs Density", dataset_name, log_scale=True)
        self.plot_metric(master, "energy_mj", "Energy (mJ)", "Energy Consumption vs Density", dataset_name, log_scale=True)
        self.plot_metric(master, "throughput_bps", "Throughput (bps)", "Throughput vs Density", dataset_name, log_scale=True)
        self.plot_metric(master, "semantic_accuracy", "Semantic Accuracy", "Semantic Accuracy vs Density", dataset_name, log_scale=False)
        self.plot_metric(master, "snr_db", "SNR (dB)", "SNR Robustness vs Density", dataset_name, log_scale=False)

        print()

        return master

    # ----------------------------------------------------

    def run(self):

        kitti_master = self.process("KITTI")
        print()
        uavdt_master = self.process("UAVDT")

        combined = pd.concat([kitti_master, uavdt_master], ignore_index=True)
        combined_path = self.tables_dir / "master_comparison_combined.csv"
        combined.to_csv(combined_path, index=False)

        print()
        print("Saved combined master table :", combined_path)


if __name__ == "__main__":
    FinalComparison().run()
