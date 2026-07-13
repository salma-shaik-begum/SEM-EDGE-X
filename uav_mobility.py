
"""
=========================================================
SEM-EDGE-X Version 1.0
UAV Mobility Generator (3D Random Waypoint)
=========================================================
SUMO does not natively simulate aerial nodes, so UAV
mobility is generated separately using a 3D random
waypoint model -- the standard approach in UAV-vehicular
literature for combining ground (SUMO) and aerial mobility.

Each UAV moves between random waypoints within the same
edge-cell coverage area as the SUMO grid, at a fixed
altitude band typical of low-altitude UAV operations
(50-150m), and its distance to the ground-based edge node
is computed in full 3D (accounting for altitude).
=========================================================
"""

import numpy as np
import pandas as pd
from pathlib import Path


class UAVMobility:

    def __init__(self, seed=42):

        self.project = Path("/content/drive/MyDrive/SEM-EDGE-X")
        self.results_dir = self.project / "outputs" / "results"
        self.results_dir.mkdir(parents=True, exist_ok=True)

        self.rng = np.random.default_rng(seed)

        # Match the SUMO grid coverage area (4x4 grid, 200m spacing -> 600m x 600m)
        self.area_size_m = 600
        self.edge_node_pos = (self.area_size_m / 2, self.area_size_m / 2, 0)  # ground-level edge node

        self.altitude_min_m = 50
        self.altitude_max_m = 150

        self.uav_speed_mps = (10, 20)  # typical low-altitude UAV speed range

        self.sim_duration_s = 300
        self.timestep_s = 1.0

    # ----------------------------------------------------
    def random_waypoint(self):
        x = self.rng.uniform(0, self.area_size_m)
        y = self.rng.uniform(0, self.area_size_m)
        z = self.rng.uniform(self.altitude_min_m, self.altitude_max_m)
        return np.array([x, y, z])

    # ----------------------------------------------------
    def simulate_uav_trajectory(self, uav_id, density):

        pos = self.random_waypoint()
        target = self.random_waypoint()
        speed = self.rng.uniform(*self.uav_speed_mps)

        records = []

        for t in np.arange(0, self.sim_duration_s, self.timestep_s):

            direction = target - pos
            dist_to_target = np.linalg.norm(direction)

            if dist_to_target < 1.0:
                target = self.random_waypoint()
                direction = target - pos
                dist_to_target = np.linalg.norm(direction)
                speed = self.rng.uniform(*self.uav_speed_mps)

            step = direction / (dist_to_target + 1e-9) * speed * self.timestep_s
            pos = pos + step

            distance_to_edge = np.linalg.norm(pos - np.array(self.edge_node_pos))

            records.append({
                "density": density,
                "time_s": t,
                "uav_id": uav_id,
                "x": pos[0],
                "y": pos[1],
                "altitude_m": pos[2],
                "speed_mps": speed,
                "distance_to_edge_m": distance_to_edge,
            })

        return records

    # ----------------------------------------------------
    def process_density(self, num_uavs, density):

        print("=" * 60)
        print(f"UAV Mobility : density={density} ({num_uavs} UAVs)")
        print("=" * 60)

        all_records = []
        for uav_id in range(num_uavs):
            records = self.simulate_uav_trajectory(uav_id, density)
            all_records.extend(records)

        df = pd.DataFrame(all_records)
        print(f"Generated {len(df)} UAV-timestep records")
        print()

        return df

    # ----------------------------------------------------
    def run(self, density_levels=None, uav_fraction=0.3):

        # UAVs typically make up a fraction of total nodes in UAV-vehicular scenarios
        if density_levels is None:
            density_levels = [10, 25, 50, 100, 150]

        all_records = []

        for density in density_levels:
            num_uavs = max(1, int(density * uav_fraction))
            df = self.process_density(num_uavs, density)
            all_records.append(df)

        combined = pd.concat(all_records, ignore_index=True)

        save_path = self.results_dir / "uav_mobility_traces.csv"
        combined.to_csv(save_path, index=False)

        print("=" * 60)
        print("Saved UAV mobility traces :", save_path)
        print("=" * 60)
        print()
        print(combined.groupby("density")["distance_to_edge_m"].describe())

        return combined


if __name__ == "__main__":
    UAVMobility().run()
