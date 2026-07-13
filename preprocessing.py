
"""
=========================================================
SEM-EDGE-X Version 2.0
Image Preprocessing Module
=========================================================
"""

from pathlib import Path
import cv2


class ImagePreprocessor:

    def __init__(self):

        self.project = Path("/content/drive/MyDrive/SEM-EDGE-X")

        self.kitti = self.project / "datasets" / "KITTI"

        self.uavdt = self.project / "datasets" / "UAVDT"

    def preprocess_image(self, image_path):

        image = cv2.imread(str(image_path))

        if image is None:
            return None

        image = cv2.resize(image, (640, 640))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = image.astype("float32") / 255.0

        return image

    def preprocess_dataset(self, folder, dataset_name):

        image_files = []

        image_files.extend(folder.rglob("*.png"))
        image_files.extend(folder.rglob("*.jpg"))
        image_files.extend(folder.rglob("*.jpeg"))

        print("=" * 60)
        print(dataset_name)
        print("=" * 60)
        print("Images Found :", len(image_files))

        processed = 0

        # Process only first 10 images for testing
        for image_path in image_files[:10]:

            image = self.preprocess_image(image_path)

            if image is not None:
                processed += 1

        print("Successfully Processed :", processed)
        print()

    def run(self):

        self.preprocess_dataset(self.kitti, "KITTI")

        self.preprocess_dataset(self.uavdt, "UAVDT")
