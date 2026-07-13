
"""
=========================================================
SEM-EDGE-X Version 2.0
Semantic Feature Extractor
=========================================================
Extracts semantic image features from KITTI and UAVDT
and stores them as a CSV file for later modules.
"""

import cv2
import numpy as np
import pandas as pd
from pathlib import Path


class SemanticFeatureExtractor:

    def __init__(self):

        self.project = Path("/content/drive/MyDrive/SEM-EDGE-X")

        self.kitti = self.project / "datasets" / "KITTI"

        self.uavdt = self.project / "datasets" / "UAVDT"

        self.output = self.project / "outputs"

        self.output.mkdir(exist_ok=True)

    # ----------------------------------------------------

    def image_list(self, folder):

        images = []

        for ext in ["*.png","*.jpg","*.jpeg"]:

            images.extend(folder.rglob(ext))

        return sorted(images)

    # ----------------------------------------------------

    def entropy(self, image):

        hist = cv2.calcHist([image],[0],None,[256],[0,256])

        hist = hist.ravel()

        prob = hist / np.sum(hist)

        prob = prob[prob>0]

        return -np.sum(prob*np.log2(prob))

    # ----------------------------------------------------

    def feature_vector(self, image_path):

        img = cv2.imread(str(image_path),
                         cv2.IMREAD_GRAYSCALE)

        img = cv2.resize(img,(256,256))

        sobelx = cv2.Sobel(img,cv2.CV_64F,1,0)

        sobely = cv2.Sobel(img,cv2.CV_64F,0,1)

        gradient = np.sqrt(sobelx**2 + sobely**2)

        edges = cv2.Canny(img,100,200)

        lap = cv2.Laplacian(img,cv2.CV_64F)

        feature = {

            "image": image_path.name,

            "mean":
                float(np.mean(img)),

            "std":
                float(np.std(img)),

            "gradient":
                float(np.mean(gradient)),

            "edge_pixels":
                int(np.sum(edges>0)),

            "laplacian":
                float(lap.var()),

            "entropy":
                float(self.entropy(img))

        }

        return feature

    # ----------------------------------------------------

    def process(self,dataset_name,folder,max_images=100):

        print("="*60)

        print(dataset_name)

        print("="*60)

        images=self.image_list(folder)

        print("Images Found :",len(images))

        features=[]

        for i,image in enumerate(images[:max_images]):

            features.append(
                self.feature_vector(image)
            )

            if (i+1)%10==0:

                print(f"Processed {i+1} images")

        df=pd.DataFrame(features)

        csv_path=self.output/f"{dataset_name.lower()}_semantic_features.csv"

        df.to_csv(csv_path,index=False)

        print()

        print("CSV Saved :",csv_path)

        print("Total Feature Vectors :",len(df))

        print()

        print(df.head())

    # ----------------------------------------------------

    def run(self):

        self.process("KITTI",self.kitti)

        print()

        self.process("UAVDT",self.uavdt)


if __name__=="__main__":

    SemanticFeatureExtractor().run()
