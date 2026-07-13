"""
=========================================================
SEM-EDGE-X Version 2.0
Dataset Validator
=========================================================
"""

from pathlib import Path


class DatasetValidator:

    def __init__(self):

        self.project = Path("/content/drive/MyDrive/SEM-EDGE-X")

        self.kitti = self.project / "datasets" / "KITTI"

        self.uavdt = self.project / "datasets" / "UAVDT"

    def count_files(self, folder, extensions):

        total = 0

        for ext in extensions:
            total += len(list(folder.rglob(f"*.{ext}")))

        return total

    def validate_dataset(self, folder, name):

        print("=" * 60)
        print(f"{name} DATASET")
        print("=" * 60)

        if not folder.exists():
            print(f"{name} folder not found.")
            return False

        images = self.count_files(folder, ["png", "jpg", "jpeg"])
        labels = self.count_files(folder, ["txt"])

        print(f"Images      : {images}")
        print(f"Label Files : {labels}")

        if images == 0:
            print("No images found.")
            return False

        print(f"{name} validation successful.\n")

        return True

    def validate(self):

        print("\nSEM-EDGE-X DATASET VALIDATION\n")

        kitti = self.validate_dataset(self.kitti, "KITTI")

        uavdt = self.validate_dataset(self.uavdt, "UAVDT")

        print("=" * 60)

        if kitti and uavdt:
            print("ALL DATASETS VALIDATED SUCCESSFULLY")
        else:
            print("VALIDATION FAILED")

        print("=" * 60)


    # Auto-added wrapper for pipeline compatibility
    def run(self):
        self.validate()
