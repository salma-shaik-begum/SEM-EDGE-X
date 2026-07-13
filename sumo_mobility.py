
"""
=========================================================
SEM-EDGE-X Version 1.0
SUMO Mobility Generator (Vehicular)
=========================================================
Generates a synthetic grid road network representing an
edge-cell coverage area, injects vehicles at each target
density level, runs a SUMO simulation, and extracts each
vehicle's distance-to-edge-node over time via Floating
Car Data (FCD) output.

NOTE: SUMO models ground vehicles only. UAV mobility is
handled separately (see uav_mobility.py) using a 3D
random-waypoint model, as is standard practice when
combining SUMO with UAV-vehicular scenarios in the
literature -- this is NOT native SUMO aerial support.
=========================================================
"""

import subprocess
import numpy as np
import pandas as pd
import xml.etree.ElementTree as ET
from pathlib import Path


class SumoMobility:

    def __init__(self, seed=42):

        self.project = Path("/content/drive/MyDrive/SEM-EDGE-X")
        self.sumo_dir = self.project / "datasets" / "sumo"
        self.sumo_dir.mkdir(parents=True, exist_ok=True)

        self.results_dir = self.project / "outputs" / "results"
        self.results_dir.mkdir(parents=True, exist_ok=True)

        self.rng = np.random.default_rng(seed)
        self.seed = seed

        # Grid network parameters -- represents one edge-cell coverage area
        self.grid_size = 4          # 4x4 grid of intersections
        self.grid_length_m = 200    # 200m between intersections -> ~600m x 600m cell
        self.sim_duration_s = 300   # 5 minutes of simulated traffic

        # Edge node is placed at the center of the grid
        self.edge_node_pos = (self.grid_size * self.grid_length_m / 2,
                               self.grid_size * self.grid_length_m / 2)

        self.randomtrips_path = "/usr/share/sumo/tools/randomTrips.py"
        self.netgenerate_bin = "/usr/bin/netgenerate"
        self.sumo_bin = "/usr/bin/sumo"
        self.duarouter_bin = "/usr/bin/duarouter"
        self.python_bin = "/usr/bin/python3"

        self._verify_binaries()

    # ----------------------------------------------------
    def _verify_binaries(self):
        import os
        missing = []
        for path in [self.netgenerate_bin, self.sumo_bin, self.duarouter_bin,
                     self.python_bin, self.randomtrips_path]:
            if not os.path.exists(path):
                missing.append(path)
        if missing:
            raise RuntimeError(
                "Missing SUMO components: " + ", ".join(missing) +
                " -- SUMO may need to be reinstalled in this runtime."
            )
        print("All SUMO binaries verified present.")

    # ----------------------------------------------------
    def generate_network(self):

        net_file = self.sumo_dir / "grid.net.xml"

        cmd = (
            f"{self.netgenerate_bin} --grid "
            f"--grid.number={self.grid_size} "
            f"--grid.length={self.grid_length_m} "
            f"--output-file={net_file} "
            f"--no-turnarounds"
        )

        result = subprocess.run(cmd, shell=True, capture_output=True, text=True)

        if not net_file.exists():
            print("NETWORK GENERATION FAILED")
            print(result.stdout)
            print(result.stderr)
            raise RuntimeError("netgenerate failed to produce network file")

        print("Network generated :", net_file)
        return net_file

    # ----------------------------------------------------
    def generate_trips(self, net_file, num_vehicles, density_tag):

        trips_file = self.sumo_dir / f"trips_{density_tag}.trips.xml"
        routes_file = self.sumo_dir / f"routes_{density_tag}.rou.xml"

        # period = seconds between vehicle insertions; smaller period -> more vehicles
        period = max(0.1, self.sim_duration_s / num_vehicles)

        cmd = (
            f"{self.python_bin} {self.randomtrips_path} "
            f"-n {net_file} "
            f"-r {routes_file} "
            f"-o {trips_file} "
            f"-e {self.sim_duration_s} "
            f"-p {period} "
            f"--seed {self.seed} "
            f"--validate"
        )

        result = subprocess.run(cmd, shell=True, capture_output=True, text=True)

        if not routes_file.exists():
            print("TRIP GENERATION FAILED for density", density_tag)
            print(result.stdout[-1500:])
            print(result.stderr[-1500:])
            raise RuntimeError(f"randomTrips.py failed for density {density_tag}")

        return routes_file

    # ----------------------------------------------------
    def run_simulation(self, net_file, routes_file, density_tag):

        fcd_file = self.sumo_dir / f"fcd_{density_tag}.xml"
        config_file = self.sumo_dir / f"sim_{density_tag}.sumocfg"

        config_xml = f'''<?xml version="1.0" encoding="UTF-8"?>
<configuration>
    <input>
        <net-file value="{net_file.name}"/>
        <route-files value="{routes_file.name}"/>
    </input>
    <time>
        <begin value="0"/>
        <end value="{self.sim_duration_s}"/>
    </time>
</configuration>
'''
        config_file.write_text(config_xml)

        cmd = (
            f"{self.sumo_bin} -c {config_file} "
            f"--fcd-output {fcd_file} "
            f"--no-step-log --no-warnings"
        )

        result = subprocess.run(cmd, shell=True, capture_output=True, text=True, cwd=str(self.sumo_dir))

        if not fcd_file.exists():
            print("SIMULATION FAILED for density", density_tag)
            print(result.stdout[-1500:])
            print(result.stderr[-1500:])
            raise RuntimeError(f"sumo simulation failed for density {density_tag}")

        return fcd_file

    # ----------------------------------------------------
    def parse_fcd(self, fcd_file, density):

        tree = ET.parse(fcd_file)
        root = tree.getroot()

        records = []

        for timestep in root.findall("timestep"):
            time = float(timestep.get("time"))

            for vehicle in timestep.findall("vehicle"):
                vid = vehicle.get("id")
                x = float(vehicle.get("x"))
                y = float(vehicle.get("y"))
                speed = float(vehicle.get("speed"))

                distance_to_edge = np.sqrt(
                    (x - self.edge_node_pos[0]) ** 2 +
                    (y - self.edge_node_pos[1]) ** 2
                )

                records.append({
                    "density": density,
                    "time_s": time,
                    "vehicle_id": vid,
                    "x": x,
                    "y": y,
                    "speed_mps": speed,
                    "distance_to_edge_m": distance_to_edge,
                })

        return pd.DataFrame(records)

    # ----------------------------------------------------
    def process_density(self, num_vehicles, density_tag):

        print("=" * 60)
        print(f"SUMO Simulation : density={density_tag} ({num_vehicles} vehicles)")
        print("=" * 60)

        net_file = self.sumo_dir / "grid.net.xml"
        if not net_file.exists():
            net_file = self.generate_network()

        routes_file = self.generate_trips(net_file, num_vehicles, density_tag)
        print("Trips generated :", routes_file)

        fcd_file = self.run_simulation(net_file, routes_file, density_tag)
        print("Simulation complete, FCD saved :", fcd_file)

        df = self.parse_fcd(fcd_file, density_tag)
        print(f"Parsed {len(df)} vehicle-timestep records")
        print()

        return df

    # ----------------------------------------------------
    def run(self, density_levels=None):

        if density_levels is None:
            density_levels = [10, 25, 50, 100, 150]

        all_records = []

        for density in density_levels:
            df = self.process_density(density, density)
            all_records.append(df)

        combined = pd.concat(all_records, ignore_index=True)

        save_path = self.results_dir / "sumo_mobility_traces.csv"
        combined.to_csv(save_path, index=False)

        print("=" * 60)
        print("Saved combined mobility traces :", save_path)
        print("=" * 60)
        print()
        print(combined.groupby("density")["distance_to_edge_m"].describe())

        return combined


if __name__ == "__main__":
    SumoMobility().run()
