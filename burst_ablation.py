
"""
=========================================================
SEM-EDGE-X Version 1.0
Burst-Load Ablation: Multi-Agent vs. Centralized
=========================================================
Simulates a sudden burst of high-priority tasks arriving
faster than agents can release capacity -- exposing the
key mechanistic difference between routing strategies:

  - CENTRALIZED (semantic_router.py logic): stateless,
    assigns purely on the task's priority score against
    fixed percentile thresholds. Has no awareness of how
    many tasks a node has already been assigned in this
    window, so it can overload a single node arbitrarily.

  - MULTI-AGENT (contract-net): each bid includes a
    load_penalty term that degrades as an agent's current
    load rises, so the negotiator naturally redirects
    overflow to less-loaded agents once one saturates.

Metric: peak load on any single node (overload factor
relative to capacity), and Jain's Fairness Index during
the burst window specifically.
=========================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from multi_agent import EdgeNodeAgent


class BurstAblation:

    def __init__(self, seed=42, burst_size=40):

        self.project = Path("/content/drive/MyDrive/SEM-EDGE-X")
        self.results_dir = self.project / "outputs" / "results"
        self.figures_dir = self.project / "outputs" / "figures"
        self.tables_dir = self.project / "tables"

        self.rng = np.random.default_rng(seed)
        self.burst_size = burst_size

        # Same three roles/capacities as multi_agent.py, for direct comparability
        self.node_capacities = {"EDGE_A": 15, "EDGE_B": 25, "EDGE_C": 40}

    # ----------------------------------------------------
    def jains_fairness_index(self, loads):
        loads = np.array(loads, dtype=float)
        n = len(loads)
        denom = n * np.sum(loads ** 2)
        return (loads.sum() ** 2) / denom if denom > 0 else 0.0

    # ----------------------------------------------------
    def simulate_centralized_burst(self, task_scores):
        """
        Centralized threshold routing: every task with score >= t1
        goes to EDGE_A, regardless of EDGE_A's current committed
        load -- this is the actual behavior of semantic_router.py's
        percentile-threshold logic applied task-by-task.
        """
        t1 = np.percentile(task_scores, 70)
        t2 = np.percentile(task_scores, 40)

        loads = {"EDGE_A": 0, "EDGE_B": 0, "EDGE_C": 0}

        for score in task_scores:
            if score >= t1:
                loads["EDGE_A"] += 1
            elif score >= t2:
                loads["EDGE_B"] += 1
            else:
                loads["EDGE_C"] += 1

        return loads

    # ----------------------------------------------------
    def simulate_multiagent_burst(self, task_scores):
        """
        Contract-net negotiation across the burst -- no release
        cycles during the burst window (worst case: tasks arrive
        faster than completion), so load accumulates and bids
        degrade for saturated agents, causing natural redirection.
        """
        agents = [
            EdgeNodeAgent("EDGE_A", "HIGH_PERF", capacity=15, base_distance_range=(50, 200)),
            EdgeNodeAgent("EDGE_B", "STANDARD", capacity=25, base_distance_range=(100, 350)),
            EdgeNodeAgent("EDGE_C", "LOW_PRIORITY", capacity=40, base_distance_range=(150, 500)),
        ]

        distance_m = 200  # fixed for this controlled stress test (isolates load effect)

        for score in task_scores:
            bids = [(a, a.compute_bid(score, distance_m, self.rng)) for a in agents]
            winner, _ = max(bids, key=lambda x: x[1])
            winner.accept_task(0.0)
            # NOTE: no release_task() calls during the burst window

        return {a.name: a.current_load for a in agents}

    # ----------------------------------------------------
    def process(self, dataset_name):

        print("=" * 60)
        print("Burst-Load Ablation :", dataset_name, f"({self.burst_size} high-priority tasks)")
        print("=" * 60)

        # Generate a burst skewed toward high priority scores (0.6-0.95),
        # representing a real-world scenario like a traffic incident or
        # emergency-response event generating many urgent semantic tasks
        task_scores = self.rng.uniform(0.6, 0.95, size=self.burst_size)

        centralized_loads = self.simulate_centralized_burst(task_scores)
        agent_loads = self.simulate_multiagent_burst(task_scores)

        nodes = ["EDGE_A", "EDGE_B", "EDGE_C"]

        cent_vals = [centralized_loads[n] for n in nodes]
        agent_vals = [agent_loads[n] for n in nodes]

        cent_overload = max(0, cent_vals[0] - self.node_capacities["EDGE_A"])
        agent_overload = max(0, agent_vals[0] - self.node_capacities["EDGE_A"])

        cent_fairness = self.jains_fairness_index(cent_vals)
        agent_fairness = self.jains_fairness_index(agent_vals)

        print()
        print(f"Centralized load per node : {dict(zip(nodes, cent_vals))}")
        print(f"  EDGE_A capacity: {self.node_capacities['EDGE_A']}, overload: +{cent_overload} tasks over capacity")
        print(f"  Jain's Fairness Index: {cent_fairness:.4f}")
        print()
        print(f"Multi-Agent load per node : {dict(zip(nodes, agent_vals))}")
        print(f"  EDGE_A capacity: {self.node_capacities['EDGE_A']}, overload: +{agent_overload} tasks over capacity")
        print(f"  Jain's Fairness Index: {agent_fairness:.4f}")
        print()

        result_df = pd.DataFrame({
            "node": nodes,
            "centralized_load": cent_vals,
            "multi_agent_load": agent_vals,
            "capacity": [self.node_capacities[n] for n in nodes],
        })
        result_df["dataset"] = dataset_name
        result_df["centralized_edgeA_overload"] = cent_overload
        result_df["multi_agent_edgeA_overload"] = agent_overload
        result_df["centralized_fairness_index"] = cent_fairness
        result_df["multi_agent_fairness_index"] = agent_fairness

        save_path = self.tables_dir / f"burst_ablation_{dataset_name.lower()}.csv"
        result_df.to_csv(save_path, index=False)
        print("Saved :", save_path)

        # ---- Figure ----
        fig, ax = plt.subplots(figsize=(8, 5))
        x = np.arange(len(nodes))
        width = 0.35

        bars1 = ax.bar(x - width/2, cent_vals, width, label=f"Centralized (J={cent_fairness:.3f})", color="#d62728")
        bars2 = ax.bar(x + width/2, agent_vals, width, label=f"Multi-Agent (J={agent_fairness:.3f})", color="#2ca02c")

        for i, node in enumerate(nodes):
            cap = self.node_capacities[node]
            ax.axhline(y=cap, xmin=(i/len(nodes)), xmax=((i+1)/len(nodes)), color="black", linestyle="--", linewidth=1)

        ax.set_xlabel("Edge Node")
        ax.set_ylabel("Tasks Assigned During Burst")
        ax.set_title(f"Burst-Load Routing: Centralized vs. Multi-Agent — {dataset_name}\n(dashed line = node capacity)")
        ax.set_xticks(x)
        ax.set_xticklabels(nodes)
        ax.legend()
        ax.grid(True, alpha=0.3, axis="y")

        plt.tight_layout()
        fig_path = self.figures_dir / f"fig_burst_ablation_{dataset_name.lower()}.png"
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
        combined_path = self.tables_dir / "burst_ablation_combined.csv"
        combined.to_csv(combined_path, index=False)

        print("=" * 60)
        print("Saved combined burst ablation table :", combined_path)
        print("=" * 60)


if __name__ == "__main__":
    BurstAblation().run()
