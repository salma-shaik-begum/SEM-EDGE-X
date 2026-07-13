
"""
=========================================================
SEM-EDGE-X Version 1.0
Network / Channel Simulator
=========================================================
Simulates transmission of the 6-D semantic vector (from
CNN + PCA encoding) over a noisy wireless channel, at
varying UAV/vehicular node densities, and measures:

  - Latency (propagation + transmission + queueing)
  - SNR (channel model, density-dependent interference)
  - Throughput (Shannon capacity)
  - Energy consumption (transmit power * airtime)
  - Semantic similarity / accuracy under channel noise

Also computes the equivalent metrics for a RAW-IMAGE
baseline (sending the full image instead of the semantic
vector) so we can quantify the bandwidth/energy savings
of semantic communication -- this is the core claim of
the SEM-EDGE-X abstract.
=========================================================
"""

import numpy as np
import pandas as pd
from pathlib import Path


class NetworkSimulator:

    def __init__(self, seed=42):

        self.project = Path("/content/drive/MyDrive/SEM-EDGE-X")
        self.output = self.project / "outputs"
        self.results_dir = self.output / "results"
        self.results_dir.mkdir(parents=True, exist_ok=True)

        self.rng = np.random.default_rng(seed)

        # ---- Fixed physical-layer constants ----
        self.bandwidth_hz = 5e6          # 5 MHz channel (typical 6G-lite edge slice)
        self.tx_power_w = 0.5            # transmit power, watts
        self.noise_power_w = 1e-9        # thermal noise floor
        self.light_speed = 3e8           # m/s
        self.carrier_freq_hz = 28e9      # 28 GHz (mmWave, typical 6G band)
        self.tx_antenna_gain_db = 24     # typical mmWave beamforming TX gain (phased array)
        self.rx_antenna_gain_db = 18     # typical mmWave beamforming RX gain

        # ---- Payload sizes ----
        self.semantic_vector_bits = 6 * 32     # 6 float32 values
        self.raw_image_bits = 224 * 224 * 3 * 8  # typical CNN input image, uncompressed

        # ---- Density levels to sweep (nodes per edge cell) ----
        self.density_levels = [10, 25, 50, 100, 150]

        # ---- Load real mobility traces (SUMO vehicles + UAV random-waypoint) ----
        self.results_dir = self.project / "outputs" / "results"
        self.mobility_pool = self._load_mobility_pool()

    # ----------------------------------------------------
    def _load_mobility_pool(self):
        """
        Loads SUMO vehicular traces and UAV random-waypoint traces,
        combines them per density level into a pool of real
        distance-to-edge-node samples. Falls back to synthetic
        uniform sampling if traces are not found (e.g. mobility
        modules not yet run in this session).
        """
        pool = {}

        sumo_path = self.results_dir / "sumo_mobility_traces.csv"
        uav_path = self.results_dir / "uav_mobility_traces.csv"

        if sumo_path.exists() and uav_path.exists():
            sumo_df = pd.read_csv(sumo_path)
            uav_df = pd.read_csv(uav_path)

            for density in self.density_levels:
                veh_dists = sumo_df[sumo_df["density"] == density]["distance_to_edge_m"].values
                uav_dists = uav_df[uav_df["density"] == density]["distance_to_edge_m"].values
                combined = np.concatenate([veh_dists, uav_dists])
                if len(combined) > 0:
                    pool[density] = combined

            print("Loaded real SUMO + UAV mobility traces for distance sampling.")
        else:
            print("[WARN] Mobility traces not found -- falling back to synthetic uniform distances.")

        return pool

    # ----------------------------------------------------
    def sample_distance(self, density):
        """
        Draws a distance-to-edge-node sample from real mobility
        traces if available for this density level, otherwise
        falls back to synthetic uniform sampling.
        """
        if density in self.mobility_pool and len(self.mobility_pool[density]) > 0:
            return float(self.rng.choice(self.mobility_pool[density]))
        return self.rng.uniform(50, 500)

    # ----------------------------------------------------
    def path_loss_db(self, distance_m):
        # Free-space path loss (Friis)
        fspl = 20 * np.log10(distance_m) + 20 * np.log10(self.carrier_freq_hz) + 20 * np.log10(4 * np.pi / self.light_speed)
        return fspl

    # ----------------------------------------------------
    def rayleigh_fading_db(self):
        # Rayleigh fading magnitude -> dB
        h = self.rng.rayleigh(scale=1.0)
        return 20 * np.log10(h + 1e-6)

    # ----------------------------------------------------
    def compute_snr_db(self, distance_m, density):
        path_loss = self.path_loss_db(distance_m)
        fading = self.rayleigh_fading_db()

        # Link budget: TX power + antenna gains - path loss + fading
        rx_power_dbw = (
            10 * np.log10(self.tx_power_w)
            + self.tx_antenna_gain_db
            + self.rx_antenna_gain_db
            - path_loss
            + fading
        )
        rx_power_w = 10 ** (rx_power_dbw / 10)

        # Density-dependent co-channel interference: more nodes -> more interference
        interference_w = self.noise_power_w * (1 + 0.05 * density)

        snr_linear = rx_power_w / interference_w
        snr_db = 10 * np.log10(max(snr_linear, 1e-12))

        return snr_db, snr_linear

    # ----------------------------------------------------
    def shannon_throughput_bps(self, snr_linear):
        return self.bandwidth_hz * np.log2(1 + max(snr_linear, 0))

    # ----------------------------------------------------
    def queueing_delay_s(self, density, service_rate_hz=500):
        # Simple M/M/1 approximation: more nodes sharing an edge node -> higher queueing delay
        arrival_rate = density * 2.0   # avg packets/sec per node context
        rho = min(arrival_rate / service_rate_hz, 0.98)  # utilization, capped
        return rho / (service_rate_hz * (1 - rho))

    # ----------------------------------------------------
    def simulate_transmission(self, payload_bits, distance_m, density):

        snr_db, snr_linear = self.compute_snr_db(distance_m, density)
        throughput_bps = self.shannon_throughput_bps(snr_linear)

        propagation_delay_s = distance_m / self.light_speed
        transmission_delay_s = payload_bits / max(throughput_bps, 1.0)
        queue_delay_s = self.queueing_delay_s(density)

        total_latency_s = propagation_delay_s + transmission_delay_s + queue_delay_s

        energy_j = self.tx_power_w * transmission_delay_s

        return {
            "snr_db": snr_db,
            "throughput_bps": throughput_bps,
            "latency_ms": total_latency_s * 1000,
            "energy_mj": energy_j * 1000,
        }

    # ----------------------------------------------------
    def channel_noise_semantic_vector(self, vector, snr_db):
        # Add Gaussian noise scaled by SNR to simulate degradation
        # of the semantic vector as it crosses the noisy channel.
        signal_power = np.mean(np.square(vector)) + 1e-9
        snr_linear = 10 ** (snr_db / 10)
        noise_power = signal_power / max(snr_linear, 1e-6)
        noise = self.rng.normal(0, np.sqrt(noise_power), size=len(vector))
        return np.array(vector) + noise

    # ----------------------------------------------------
    def cosine_similarity(self, a, b):
        a = np.array(a)
        b = np.array(b)
        denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-9
        return float(np.dot(a, b) / denom)

    # ----------------------------------------------------
    def process(self, file_name, dataset_name):

        path = self.output / file_name
        df = pd.read_csv(path)

        print("=" * 60)
        print("Network Simulation :", dataset_name)
        print("=" * 60)

        cnn_cols = ["cnn_1", "cnn_2", "cnn_3", "cnn_4", "cnn_5", "cnn_6"]

        records = []

        for density in self.density_levels:

            for _, row in df.iterrows():

                distance_m = self.sample_distance(density)  # real SUMO/UAV mobility-derived distance

                semantic_vector = [row[c] for c in cnn_cols]

                # ---- Semantic transmission (SEM-EDGE-X) ----
                sem_result = self.simulate_transmission(
                    self.semantic_vector_bits, distance_m, density
                )

                noisy_vector = self.channel_noise_semantic_vector(
                    semantic_vector, sem_result["snr_db"]
                )
                semantic_similarity = self.cosine_similarity(semantic_vector, noisy_vector)
                semantic_accuracy = max(0.0, min(1.0, semantic_similarity))

                # ---- Raw image baseline (conventional data-centric) ----
                raw_result = self.simulate_transmission(
                    self.raw_image_bits, distance_m, density
                )

                records.append({
                    "dataset": dataset_name,
                    "image": row["image"],
                    "density": density,
                    "distance_m": distance_m,
                    "assigned_node": row.get("assigned_node", None),
                    "sem_snr_db": sem_result["snr_db"],
                    "sem_latency_ms": sem_result["latency_ms"],
                    "sem_throughput_bps": sem_result["throughput_bps"],
                    "sem_energy_mj": sem_result["energy_mj"],
                    "semantic_similarity": semantic_similarity,
                    "semantic_accuracy": semantic_accuracy,
                    "raw_snr_db": raw_result["snr_db"],
                    "raw_latency_ms": raw_result["latency_ms"],
                    "raw_throughput_bps": raw_result["throughput_bps"],
                    "raw_energy_mj": raw_result["energy_mj"],
                })

            print(f"  Density {density:4d} nodes -> done")

        result_df = pd.DataFrame(records)

        save_path = self.results_dir / f"network_metrics_{dataset_name.lower()}.csv"
        result_df.to_csv(save_path, index=False)

        print()
        print("Saved :", save_path)
        print()

        # ---- Summary per density level ----
        summary = result_df.groupby("density").agg({
            "sem_latency_ms": "mean",
            "raw_latency_ms": "mean",
            "sem_energy_mj": "mean",
            "raw_energy_mj": "mean",
            "sem_throughput_bps": "mean",
            "raw_throughput_bps": "mean",
            "semantic_accuracy": "mean",
            "sem_snr_db": "mean",
        }).reset_index()

        summary_path = self.results_dir / f"network_summary_{dataset_name.lower()}.csv"
        summary.to_csv(summary_path, index=False)

        print("Summary by density level:")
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
    NetworkSimulator().run()
