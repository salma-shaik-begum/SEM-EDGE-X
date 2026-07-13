
"""
=========================================================
SEM-EDGE-X Version 1.0
Ablation: Multi-Agent vs. Centralized Routing
=========================================================
Compares the centralized threshold-based router
(semantic_router.py) against the multi-agent contract-net
negotiator (multi_agent.py) using Jain's Fairness Index --
the standard load-balancing fairness metric in distributed
systems / networking literature.

Jain's Fairness Index (Jain, Chiu, Hawe 1984):
    J(x1..xn) = (sum(xi))^2 / (n * sum(xi^2))
    Range: [1/n, 1.0]. 1.0 = perfectly balanced load.
=========================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


class AblationComparison:

    def __init__(self):

        self.project = Path("/content/drive/MyDrive/SEM-EDGE-X")
        self.output = self.project / "outputs"
        self.results_dir = self.output / "results"
        self.figures_dir = self.output / "figures"
        self.tables_dir = self.project / "tables"

    # ----------------------------------------------------
    def jains_fairness_index(self, loads):
        loads = np.array(loads, dtype=float)
        n = len(loads)
        numerator = (loads.sum()) ** 2
        denominator = n * np.sum(loads ** 2)
        return numerator / denominator if denominator > 0 else 0.0

    # ----------------------------------------------------
    def process(self, dataset_name):

        print("=" * 60)
        print("Ablation : Multi-Agent vs. Centralized -", dataset_name)
        print("=" * 60)

        # ---- Centralized routing distribution ----
        centralized_path = self.output / f"{dataset_name.lower()}_routed_v2.csv"
        centralized_df = pd.read_csv(centralized_path)
        centralized_counts = centralized_df["assigned_node"].value_counts()

        # ---- Multi-agent negotiated distribution ----
        agent_path = self.results_dir / f"multi_agent_routing_{dataset_name.lower()}.csv"
        agent_df = pd.read_csv(agent_path)
        agent_counts = agent_df["negotiated_agent"].value_counts()

        # Normalize node names for comparison (centralized uses long names)
        name_map = {
            "EDGE_A (HIGH PERFORMANCE NODE)": "EDGE_A",
            "EDGE_B (STANDARD NODE)": "EDGE_B",
            "EDGE_C (LOW PRIORITY NODE)": "EDGE_C",
        }
        centralized_counts.index = [name_map.get(i, i) for i in centralized_counts.index]

        nodes = ["EDGE_A", "EDGE_B", "EDGE_C"]
        centralized_loads = [centralized_counts.get(n, 0) for n in nodes]
        agent_loads = [agent_counts.get(n, 0) for n in nodes]

        centralized_fairness = self.jains_fairness_index(centralized_loads)
        agent_fairness = self.jains_fairness_index(agent_loads)

        print()
        print(f"Centralized routing load per node : {dict(zip(nodes, centralized_loads))}")
        print(f"Centralized Jain's Fairness Index  : {centralized_fairness:.4f}")
        print()
        print(f"Multi-Agent negotiated load per node : {dict(zip(nodes, agent_loads))}")
        print(f"Multi-Agent Jain's Fairness Index     : {agent_fairness:.4f}")
        print()

        improvement = ((agent_fairness - centralized_fairness) / centralized_fairness) * 100
        print(f"Fairness improvement (multi-agent vs centralized): {improvement:+.2f}%")
        print()

        # ---- Save comparison table ----
        result_df = pd.DataFrame({
            "node": nodes,
            "centralized_load": centralized_loads,
            "multi_agent_load": agent_loads,
        })
        result_df["dataset"] = dataset_name
        result_df["centralized_fairness_index"] = centralized_fairness
        result_df["multi_agent_fairness_index"] = agent_fairness

        save_path = self.tables_dir / f"ablation_routing_{dataset_name.lower()}.csv"
        result_df.to_csv(save_path, index=False)
        print("Saved :", save_path)

        # ---- Figure: side-by-side load distribution ----
        fig, ax = plt.subplots(figsize=(8, 5))
        x = np.arange(len(nodes))
        width = 0.35

        ax.bar(x - width/2, centralized_loads, width, label=f"Centralized (J={centralized_fairness:.3f})")
        ax.bar(x + width/2, agent_loads, width, label=f"Multi-Agent (J={agent_fairness:.3f})")

        ax.set_xlabel("Edge Node")
        ax.set_ylabel("Number of Tasks Assigned")
        ax.set_title(f"Routing Load Distribution: Centralized vs. Multi-Agent — {dataset_name}")
        ax.set_xticks(x)
        ax.set_xticklabels(nodes)
        ax.legend()
        ax.grid(True, alpha=0.3, axis="y")

        plt.tight_layout()
        fig_path = self.figures_dir / f"fig_ablation_routing_{dataset_name.lower()}.png"
        plt.savefig(fig_path, dpi=150)
        plt.close()

        print("Saved figure :", fig_path)
        print()

        return result_df

    # ----------------------------------------------------
    def run(self):

        kitti_result = self.process("KITTI")
        print()
        uavdt_result = self.process("UAVDT")

        combined = pd.concat([kitti_result, uavdt_result], ignore_index=True)
        combined_path = self.tables_dir / "ablation_routing_combined.csv"
        combined.to_csv(combined_path, index=False)

        print("=" * 60)
        print("Saved combined ablation table :", combined_path)
        print("=" * 60)


if __name__ == "__main__":
    AblationComparison().run()
