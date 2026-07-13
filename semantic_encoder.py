
"""
=========================================================
SEM-EDGE-X Version 5.0 (CNN-BASED)
Semantic Encoder
=========================================================
Pipeline:

CNN Feature CSV (cnn_1..cnn_6, PCA-compressed ResNet-18
embeddings, already normalized to [0,1])
      |
Cold Start Manager (adaptive fusion)
      |
Enhanced Semantic Vector
      |
Semantic Score (weighted by PCA explained variance)
      |
Priority
=========================================================
"""

import numpy as np
import pandas as pd
from pathlib import Path

from cold_start_manager import ColdStartManager


class SemanticEncoder:

    def __init__(self):

        self.project = Path("/content/drive/MyDrive/SEM-EDGE-X")
        self.output = self.project / "outputs"
        self.models_dir = self.project / "models"
        self.manager = ColdStartManager()

    # --------------------------------------------------

    def load_weights(self, dataset_key):

        weights_path = self.models_dir / f"pca_weights_{dataset_key.lower()}.npy"

        if weights_path.exists():
            return np.load(weights_path)

        # Fallback: equal weighting if PCA weights not found
        print(f"[WARN] PCA weights not found for {dataset_key}, using equal weights.")
        return np.array([1/6] * 6)

    # --------------------------------------------------

    def semantic_score(self, vector, weights):

        return float(np.dot(vector, weights))

    # --------------------------------------------------

    def priority(self, score):

        if score >= 0.70:
            return "HIGH"
        elif score >= 0.40:
            return "MEDIUM"
        return "LOW"

    # --------------------------------------------------

    def process(self, filename, dataset):

        path = self.output / filename
        df = pd.read_csv(path)

        weights = self.load_weights(dataset)

        print("=" * 60)
        print("Processing :", filename)
        print("Using PCA weights:", weights)
        print("=" * 60)

        cnn_cols = ["cnn_1", "cnn_2", "cnn_3", "cnn_4", "cnn_5", "cnn_6"]

        initial_scores = []
        enhanced_scores = []
        improvements = []
        priorities = []
        vectors = []

        for _, row in df.iterrows():

            vector = [row[c] for c in cnn_cols]

            # -----------------------------------------
            # Initial Semantic Score
            # -----------------------------------------
            initial_score = self.semantic_score(vector, weights)

            # -----------------------------------------
            # Cold-Start Enhancement
            # -----------------------------------------
            fused_vector = self.manager.process(
                image_id=row["image"],
                dataset=dataset,
                edge_node="EDGE_AUTO",
                semantic_vector=vector,
                semantic_score=initial_score
            )

            # -----------------------------------------
            # Enhanced Semantic Score
            # -----------------------------------------
            enhanced_score = self.semantic_score(fused_vector, weights)

            if initial_score > 0:
                improvement = ((enhanced_score - initial_score) / initial_score) * 100
            else:
                improvement = 0

            initial_scores.append(initial_score)
            enhanced_scores.append(enhanced_score)
            improvements.append(improvement)
            priorities.append(self.priority(enhanced_score))
            vectors.append(fused_vector)

        vectors = np.array(vectors)

        encoded = pd.DataFrame({
            "image": df["image"],
            "initial_semantic_score": initial_scores,
            "enhanced_semantic_score": enhanced_scores,
            "improvement_percent": improvements,
            "priority": priorities,
            "cnn_1": vectors[:, 0],
            "cnn_2": vectors[:, 1],
            "cnn_3": vectors[:, 2],
            "cnn_4": vectors[:, 3],
            "cnn_5": vectors[:, 4],
            "cnn_6": vectors[:, 5]
        })

        output_name = filename.replace("_cnn_features", "_encoded")
        save = self.output / output_name
        encoded.to_csv(save, index=False)

        print()
        print("Saved :", save)
        print()
        print(encoded.head())
        print()
        print(encoded["priority"].value_counts())

    # --------------------------------------------------

    def run(self):

        self.process("kitti_cnn_features.csv", "KITTI")
        print()
        self.process("uavdt_cnn_features.csv", "UAVDT")


if __name__ == "__main__":
    SemanticEncoder().run()
