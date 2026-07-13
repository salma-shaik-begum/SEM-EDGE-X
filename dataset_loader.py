
"""
=========================================================
SEM-EDGE-X Version 2.0
Dataset Loader
=========================================================
"""

import os
from pathlib import Path

class DatasetLoader:

    def __init__(self):

        self.project = Path("/content/drive/MyDrive/SEM-EDGE-X")

        self.kitti = self.project/"datasets"/"KITTI"

        self.uavdt = self.project/"datasets"/"UAVDT"

    def count_files(self, folder, extensions):

        total = 0

        for ext in extensions:
            total += len(list(Path(folder).rglob(f"*.{ext}")))

        return total

    def scan_kitti(self):

        print("="*60)
        print("KITTI DATASET")
        print("="*60)

        if not self.kitti.exists():
            print("KITTI folder not found.")
            return

        images = self.count_files(
            self.kitti,
            ["png","jpg","jpeg"]
        )

        txt = self.count_files(
            self.kitti,
            ["txt"]
        )

        print(f"Total Images : {images}")
        print(f"Calibration Files : {txt}")

    def scan_uavdt(self):

        print("="*60)
        print("UAVDT DATASET")
        print("="*60)

        if not self.uavdt.exists():
            print("UAVDT folder not found.")
            return

        images = self.count_files(
            self.uavdt,
            ["png","jpg","jpeg"]
        )

        labels = self.count_files(
            self.uavdt,
            ["txt"]
        )

        print(f"Total Images : {images}")
        print(f"YOLO Labels : {labels}")

    def run(self):

        self.scan_kitti()

        print()

        self.scan_uavdt()

