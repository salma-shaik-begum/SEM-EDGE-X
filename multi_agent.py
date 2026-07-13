
"""
=========================================================
SEM-EDGE-X Version 1.0
Multi-Agent Coordination (Contract-Net Protocol)
=========================================================
Replaces centralized threshold-based routing with autonomous
edge-node agents that negotiate task allocation via the
Contract-Net Protocol (Smith, 1980) -- the standard
multi-agent task-allocation pattern in distributed systems
literature.

Each edge node is an independent agent tracking its own
load and capacity. Each incoming task (image) broadcasts a
call-for-proposals; agents bid based on current load,
distance, and priority-role fit; the task accepts the best
bid, and the winning agent's load updates -- producing
emergent load-balancing behavior for comparison against
the centralized heuristic router.
=========================================================
"""

import numpy as np
import pandas as pd
from pathlib import Path


class EdgeNodeAgent:

    def __init__(self, name, role, capacity, base_distance_range):

        self.name = name
        self.role = role                      # "HIGH_PERF", "STANDARD", "LOW_PRIORITY"
        self.capacity = capacity              # max concurrent tasks
        self.current_load = 0
        self.base_distance_range = base_distance_range  # (min, max) meters, role-dependent
        self.tasks_won = 0
        self.total_bid_score = 0.0

    # ----------------------------------------------------
    def compute_bid(self, task_priority_score, distance_m, rng):

        # Load penalty: agents bid worse as they get busier (encourages balancing)
        load_ratio = self.current_load / max(self.capacity, 1)
        load_penalty = load_ratio ** 2

        # Role fit: HIGH_PERF agents prefer high-priority tasks, LOW_PRIORITY agents
        # are happy to take low-priority tasks (this creates natural specialization)
        role_weights = {"HIGH_PERF": 1.2, "STANDARD": 1.0, "LOW_PRIORITY": 0.8}
        role_fit = role_weights[self.role] * task_priority_score

        # Distance factor: closer nodes bid better
        distance_factor = 1.0 / (1.0 + distance_m / 200.0)

        bid = (0.5 * role_fit) + (0.3 * distance_factor) - (0.4 * load_penalty)

        # Small negotiation noise (simulates real-world bid uncertainty)
        bid += rng.normal(0, 0.02)

        return bid

    # ----------------------------------------------------
    def accept_task(self, bid_score):
        self.current_load += 1
        self.tasks_won += 1
        self.total_bid_score += bid_score

    # ----------------------------------------------------
    def release_task(self):
        self.current_load = max(0, self.current_load - 1)


class MultiAgentCoordinator:

    def __init__(self, seed=42):

        self.project = Path("/content/drive/MyDrive/SEM-EDGE-X")
        self.output = self.project / "outputs"
        self.results_dir = self.output / "results"
        self.results_dir.mkdir(parents=True, exist_ok=True)

        self.rng = np.random.default_rng(seed)

        # Three edge agents mirroring the original EDGE_A/B/C roles
        self.agents = [
            EdgeNodeAgent("EDGE_A", "HIGH_PERF", capacity=15, base_distance_range=(50, 200)),
            EdgeNodeAgent("EDGE_B", "STANDARD", capacity=25, base_distance_range=(100, 350)),
            EdgeNodeAgent("EDGE_C", "LOW_PRIORITY", capacity=40, base_distance_range=(150, 500)),
        ]

        # Periodic load decay -- simulates tasks completing and freeing capacity
        self.release_every_n_tasks = 5

    # ----------------------------------------------------
    def contract_net_round(self, task_priority_score):

        distance_m = self.rng.uniform(50, 500)

        bids = []
        for agent in self.agents:
            bid = agent.compute_bid(task_priority_score, distance_m, self.rng)
            bids.append((agent, bid))

        winner, winning_bid = max(bids, key=lambda x: x[1])
        winner.accept_task(winning_bid)

        return winner, winning_bid, distance_m

    # ----------------------------------------------------
    def process(self, file_name, dataset_name, seed_offset=0):

        path = self.output / file_name
        df = pd.read_csv(path)

        print("=" * 60)
        print("Multi-Agent Coordination :", dataset_name)
        print("=" * 60)

        # Independent RNG stream per dataset (avoids correlated outcomes
        # between datasets sharing one continuous random stream)
        self.rng = np.random.default_rng(42 + seed_offset)

        # Reset agent state for each dataset
        for agent in self.agents:
            agent.current_load = 0
            agent.tasks_won = 0
            agent.total_bid_score = 0.0

        records = []

        priority_col = "bayesian_score" if "bayesian_score" in df.columns else "semantic_score"

        for i, row in df.iterrows():

            priority_score = row[priority_col]

            winner, winning_bid, distance_m = self.contract_net_round(priority_score)

            records.append({
                "image": row["image"],
                "priority_score": priority_score,
                "negotiated_agent": winner.name,
                "winning_bid": winning_bid,
                "distance_m": distance_m,
                "agent_load_at_assignment": winner.current_load,
            })

            # Periodically release load to simulate task completion
            if (i + 1) % self.release_every_n_tasks == 0:
                for agent in self.agents:
                    agent.release_task()

        result_df = pd.DataFrame(records)

        save_path = self.results_dir / f"multi_agent_routing_{dataset_name.lower()}.csv"
        result_df.to_csv(save_path, index=False)

        print("Saved :", save_path)
        print()

        # Load distribution summary -- the key metric showing balancing behavior
        distribution = result_df["negotiated_agent"].value_counts()
        print("Task Distribution (negotiated):")
        print(distribution)
        print()

        # Compare against a naive "always pick highest-capacity agent" baseline
        # to demonstrate the negotiation actually balances load, not just dumps
        # everything on the biggest node
        naive_choice = max(self.agents, key=lambda a: a.capacity).name
        naive_fraction = (distribution.get(naive_choice, 0)) / len(result_df)

        print(f"Fraction routed to largest-capacity agent ({naive_choice}): {naive_fraction:.2%}")
        print("(Lower is better -- indicates genuine load balancing, not capacity-dumping)")
        print()

        agent_stats = pd.DataFrame([{
            "agent": a.name,
            "role": a.role,
            "capacity": a.capacity,
            "tasks_won": a.tasks_won,
            "avg_bid_score": a.total_bid_score / max(a.tasks_won, 1),
            "utilization_pct": (a.tasks_won / len(result_df)) * 100,
        } for a in self.agents])

        stats_path = self.results_dir / f"multi_agent_stats_{dataset_name.lower()}.csv"
        agent_stats.to_csv(stats_path, index=False)

        print("Agent Statistics:")
        print(agent_stats.to_string(index=False))
        print()
        print("Saved agent stats :", stats_path)

        return result_df, agent_stats

    # ----------------------------------------------------
    def run(self):

        self.process("kitti_allocation_v2.csv", "KITTI", seed_offset=0)
        print()
        self.process("uavdt_allocation_v2.csv", "UAVDT", seed_offset=1)


if __name__ == "__main__":
    MultiAgentCoordinator().run()
