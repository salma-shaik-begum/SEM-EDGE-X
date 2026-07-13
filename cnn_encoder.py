
"""
=========================================================
SEM-EDGE-X Version 1.0
CNN-Based Semantic Encoder
=========================================================
Extracts 512-D visual embeddings using a pretrained
ResNet-18 backbone, then compresses them to a 6-D
semantic latent vector via PCA (weighted by explained
variance) to preserve compatibility with the downstream
Bayesian priority, fusion, and routing modules.
=========================================================
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from pathlib import Path
from sklearn.decomposition import PCA
import joblib


class CNNEncoder:

    def __init__(self, max_images=100):

        self.project = Path("/content/drive/MyDrive/SEM-EDGE-X")

        self.kitti = self.project / "datasets" / "KITTI"
        self.uavdt = self.project / "datasets" / "UAVDT"

        self.output = self.project / "outputs"
        self.output.mkdir(exist_ok=True)

        self.models_dir = self.project / "models"
        self.models_dir.mkdir(exist_ok=True)

        self.max_images = max_images

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print("Using device:", self.device)

        # Load pretrained ResNet-18, strip the classification head
        backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.model = nn.Sequential(*list(backbone.children())[:-1])  # up to avgpool
        self.model.eval()
        self.model.to(self.device)

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    # --------------------------------------------------

    def image_list(self, folder):

        images = []
        for ext in ["*.png", "*.jpg", "*.jpeg"]:
            images.extend(folder.rglob(ext))

        return sorted(images)

    # --------------------------------------------------

    @torch.no_grad()
    def extract_embedding(self, image_path):

        img = Image.open(image_path).convert("RGB")
        tensor = self.transform(img).unsqueeze(0).to(self.device)

        features = self.model(tensor)          # shape: [1, 512, 1, 1]
        features = features.squeeze().cpu().numpy()  # shape: [512]

        return features

    # --------------------------------------------------

    def normalize_01(self, column):

        minimum = column.min()
        maximum = column.max()

        if maximum == minimum:
            return np.zeros(len(column))

        return (column - minimum) / (maximum - minimum)

    # --------------------------------------------------

    def process(self, dataset_name, folder):

        print("=" * 60)
        print("CNN Encoding :", dataset_name)
        print("=" * 60)

        images = self.image_list(folder)
        print("Images Found :", len(images))

        selected = images[:self.max_images]

        embeddings = []
        valid_names = []

        for i, image_path in enumerate(selected):

            try:
                emb = self.extract_embedding(image_path)
                embeddings.append(emb)
                valid_names.append(image_path.name)
            except Exception as e:
                print(f"Skipped {image_path.name}: {e}")

            if (i + 1) % 10 == 0:
                print(f"Processed {i + 1} images")

        embeddings = np.array(embeddings)  # shape: [N, 512]

        print()
        print("Extracted embeddings shape:", embeddings.shape)

        # -----------------------------------------
        # PCA compression to 6-D
        # -----------------------------------------
        n_components = 6
        pca = PCA(n_components=n_components, random_state=42)
        reduced = pca.fit_transform(embeddings)  # shape: [N, 6]

        explained_variance = pca.explained_variance_ratio_
        weights = explained_variance / explained_variance.sum()

        print()
        print("Explained variance ratio per component:")
        for i, v in enumerate(explained_variance):
            print(f"  PC{i+1}: {v:.4f}  (weight: {weights[i]:.4f})")

        # Save PCA model + weights for reproducibility
        pca_path = self.models_dir / f"pca_{dataset_name.lower()}.pkl"
        joblib.dump(pca, pca_path)

        weights_path = self.models_dir / f"pca_weights_{dataset_name.lower()}.npy"
        np.save(weights_path, weights)

        print()
        print("Saved PCA model :", pca_path)
        print("Saved PCA weights :", weights_path)

        # -----------------------------------------
        # Build output dataframe with normalized components
        # -----------------------------------------
        df = pd.DataFrame({
            "image": valid_names
        })

        for i in range(n_components):
            col_name = f"cnn_{i+1}"
            df[col_name] = reduced[:, i]

        # Min-max normalize each PCA dimension to [0, 1]
        # (keeps compatibility with downstream normalize() calls)
        for i in range(n_components):
            col_name = f"cnn_{i+1}"
            df[col_name] = self.normalize_01(df[col_name])

        csv_path = self.output / f"{dataset_name.lower()}_cnn_features.csv"
        df.to_csv(csv_path, index=False)

        print()
        print("CSV Saved :", csv_path)
        print("Total Feature Vectors :", len(df))
        print()
        print(df.head())

        return weights

    # --------------------------------------------------

    def run(self):

        kitti_weights = self.process("KITTI", self.kitti)
        print()
        uavdt_weights = self.process("UAVDT", self.uavdt)

        return {"KITTI": kitti_weights, "UAVDT": uavdt_weights}


if __name__ == "__main__":

    CNNEncoder().run()
