
"""
=========================================================
SEM-EDGE-X Version 1.0
Baseline Comparison Framework
=========================================================
Implements four baseline frameworks evaluated against the
same network simulator as SEM-EDGE-X, at the same density
levels, for direct comparison:

  1. CLOUD         - central node, raw image, no edge intelligence
  2. MEC            - nearest-node routing, raw image, no semantic scoring
  3. DEEPSC         - semantic vector, but no adaptive fusion/priority/trust
  4. AI_EDGE        - ML-based node selection, raw image (no compression)

Each baseline reuses NetworkSimulator's physical-layer model
for a fair, apples-to-apples comparison against SEM-EDGE-X.
=========================================================
"""

import numpy as np
import pandas as pd
from pathlib import Path

from network_simulator import NetworkSimulator


class BaselineFrameworks:

    def __init__(self, seed=42):

        self.project = Path("/content/drive/MyDrive/SEM-EDGE-X")
        self.output = self.project / "outputs"
        self.results_dir = self.output / "results"
        self.results_dir.mkdir(parents=True, exist_ok=True)

        self.sim = NetworkSimulator(seed=seed)
        self.rng = np.random.default_rng(seed)

        self.density_levels = self.sim.density_levels

    # ----------------------------------------------------
    # CLOUD: central node (always far away), raw image, no edge logic
    # ----------------------------------------------------
    def simulate_cloud(self, row, density):

        # Cloud is always "far" -- fixed long-haul distance regardless of density
        distance_m = self.rng.uniform(2000, 5000)

        result = self.sim.simulate_transmission(
            self.sim.raw_image_bits, distance_m, density
        )

        # Cloud has no semantic compression -> similarity is undefined/moot;
        # we report raw fidelity as 1.0 (full image, no semantic loss),
        # since the whole point of the cloud baseline is "perfect but slow/costly"
        return {
            "framework": "CLOUD",
            "snr_db": result["snr_db"],
            "latency_ms": result["latency_ms"],
            "throughput_bps": result["throughput_bps"],
            "energy_mj": result["energy_mj"],
            "semantic_accuracy": 1.0,
        }

    # ----------------------------------------------------
    # MEC: nearest static edge node, raw image, no semantic scoring
    # ----------------------------------------------------
    def simulate_mec(self, row, density):

        distance_m = self.rng.uniform(50, 500)  # same local range as SEM-EDGE-X

        result = self.sim.simulate_transmission(
            self.sim.raw_image_bits, distance_m, density
        )

        return {
            "framework": "MEC",
            "snr_db": result["snr_db"],
            "latency_ms": result["latency_ms"],
            "throughput_bps": result["throughput_bps"],
            "energy_mj": result["energy_mj"],
            "semantic_accuracy": 1.0,  # raw image, no semantic compression loss
        }

    # ----------------------------------------------------
    # DEEPSC-style: semantic vector, NO adaptive fusion/priority/trust layers
    # ----------------------------------------------------
    def simulate_deepsc(self, row, density, cnn_cols):

        distance_m = self.rng.uniform(50, 500)

        semantic_vector = [row[c] for c in cnn_cols]

        result = self.sim.simulate_transmission(
            self.sim.semantic_vector_bits, distance_m, density
        )

        noisy_vector = self.sim.channel_noise_semantic_vector(
            semantic_vector, result["snr_db"]
        )
        similarity = self.sim.cosine_similarity(semantic_vector, noisy_vector)

        return {
            "framework": "DeepSC",
            "snr_db": result["snr_db"],
            "latency_ms": result["latency_ms"],
            "throughput_bps": result["throughput_bps"],
            "energy_mj": result["energy_mj"],
            "semantic_accuracy": max(0.0, min(1.0, similarity)),
        }

    # ----------------------------------------------------
    # AI-assisted edge: intelligent node selection, but raw image payload
    # ----------------------------------------------------
    def simulate_ai_edge(self, row, density):

        # "Smart" routing picks the best of 3 candidate distances (simulates
        # ML-based node selection), but still sends the full raw image
        candidates = self.rng.uniform(50, 500, size=3)
        distance_m = float(np.min(candidates))  # AI picks nearest viable node

        result = self.sim.simulate_transmission(
            self.sim.raw_image_bits, distance_m, density
        )

        return {
            "framework": "AI_Edge",
            "snr_db": result["snr_db"],
            "latency_ms": result["latency_ms"],
            "throughput_bps": result["throughput_bps"],
            "energy_mj": result["energy_mj"],
            "semantic_accuracy": 1.0,
        }

    # ----------------------------------------------------
    def process(self, file_name, dataset_name):

        path = self.output / file_name
        df = pd.read_csv(path)

        print("=" * 60)
        print("Baseline Comparison :", dataset_name)
        print("=" * 60)

        cnn_cols = ["cnn_1", "cnn_2", "cnn_3", "cnn_4", "cnn_5", "cnn_6"]

        records = []

        for density in self.density_levels:

            for _, row in df.iterrows():

                for sim_fn, needs_cnn in [
                    (self.simulate_cloud, False),
                    (self.simulate_mec, False),
                    (self.simulate_deepsc, True),
                    (self.simulate_ai_edge, False),
                ]:
                    if needs_cnn:
                        res = sim_fn(row, density, cnn_cols)
                    else:
                        res = sim_fn(row, density)

                    res["dataset"] = dataset_name
                    res["image"] = row["image"]
                    res["density"] = density
                    records.append(res)

            print(f"  Density {density:4d} nodes -> done")

        result_df = pd.DataFrame(records)

        save_path = self.results_dir / f"baseline_metrics_{dataset_name.lower()}.csv"
        result_df.to_csv(save_path, index=False)

        print()
        print("Saved :", save_path)

        summary = result_df.groupby(["framework", "density"]).agg({
            "latency_ms": "mean",
            "energy_mj": "mean",
            "throughput_bps": "mean",
            "semantic_accuracy": "mean",
            "snr_db": "mean",
        }).reset_index()

        summary_path = self.results_dir / f"baseline_summary_{dataset_name.lower()}.csv"
        summary.to_csv(summary_path, index=False)

        print()
        print("Summary by framework and density:")
        print(summary.to_string(index=False))
        print()
        print("Saved summary :", summary_path)

        return result_df, summary

    # ----------------------------------------------------
    def run(self):

        self.process("kitti_routed_v2.csv", "KITTI")
        print()
        self.process("uavdt_routed_v2.csv", "UAVDT")


if __name__ == "__main__":
    BaselineFrameworks().run()
