
"""
=========================================================
SEM-EDGE-X Version 1.0
Encoder Deep Analysis
=========================================================
1. Encoder inference time (per-image wall-clock, CPU)
2. Fixed vs. Adaptive (PCA explained-variance) weighting
   comparison on semantic scores
3. Retrieval accuracy: recall@k of nearest-neighbor search
   in the 6-D PCA-compressed space vs. the full 512-D
   embedding space (proxy for how much semantic information
   survives compression, since no classification ground
   truth exists in this pipeline)
=========================================================
"""

import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors


class EncoderDeepAnalysis:

    def __init__(self, max_images=100, seed=42):

        self.project = Path("/content/drive/MyDrive/SEM-EDGE-X")
        self.results_dir = self.project / "outputs" / "results"
        self.results_dir.mkdir(parents=True, exist_ok=True)

        self.kitti = self.project / "datasets" / "KITTI"
        self.uavdt = self.project / "datasets" / "UAVDT"

        self.max_images = max_images
        self.rng = np.random.default_rng(seed)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.model = nn.Sequential(*list(backbone.children())[:-1])
        self.model.eval()
        self.model.to(self.device)

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    # ----------------------------------------------------
    def image_list(self, folder):
        images = []
        for ext in ["*.png", "*.jpg", "*.jpeg"]:
            images.extend(folder.rglob(ext))
        return sorted(images)

    # ----------------------------------------------------
    @torch.no_grad()
    def extract_embedding_timed(self, image_path):
        # Load + preprocess OUTSIDE the timed region -- this isolates
        # true model compute time from Google Drive I/O latency, which
        # is highly variable in Colab and not representative of the
        # encoder's actual computational cost.
        img = Image.open(image_path).convert("RGB")
        tensor = self.transform(img).unsqueeze(0).to(self.device)

        # Warm-up-free single-pass timing of model compute only
        start = time.perf_counter()
        features = self.model(tensor).squeeze().cpu().numpy()
        elapsed_ms = (time.perf_counter() - start) * 1000

        return features, elapsed_ms

    # ----------------------------------------------------
    def recall_at_k(self, full_embeddings, compressed_embeddings, k=5):
        """
        For each point, finds its k nearest neighbors in the full
        512-D space and in the compressed 6-D space, and measures
        the overlap (recall) between the two neighbor sets.
        High recall = compression preserves local semantic structure.
        """
        n = len(full_embeddings)
        k = min(k, n - 1)

        nn_full = NearestNeighbors(n_neighbors=k + 1).fit(full_embeddings)
        nn_compressed = NearestNeighbors(n_neighbors=k + 1).fit(compressed_embeddings)

        _, idx_full = nn_full.kneighbors(full_embeddings)
        _, idx_compressed = nn_compressed.kneighbors(compressed_embeddings)

        recalls = []
        for i in range(n):
            true_neighbors = set(idx_full[i][1:])       # exclude self
            pred_neighbors = set(idx_compressed[i][1:])  # exclude self
            overlap = len(true_neighbors & pred_neighbors)
            recalls.append(overlap / k)

        return np.mean(recalls), np.std(recalls)

    # ----------------------------------------------------
    def process(self, dataset_name, folder):

        print("=" * 60)
        print("Encoder Deep Analysis :", dataset_name)
        print("=" * 60)

        images = self.image_list(folder)[:self.max_images]

        embeddings = []
        inference_times = []
        valid_names = []

        for i, image_path in enumerate(images):
            try:
                emb, elapsed_ms = self.extract_embedding_timed(image_path)
                embeddings.append(emb)
                inference_times.append(elapsed_ms)
                valid_names.append(image_path.name)
            except Exception as e:
                print(f"Skipped {image_path.name}: {e}")

        embeddings = np.array(embeddings)
        inference_times = np.array(inference_times)

        print()
        print("--- Inference Time (per image, device={}) ---".format(self.device))
        print(f"  Mean : {inference_times.mean():.2f} ms")
        print(f"  Std  : {inference_times.std():.2f} ms")
        print(f"  Min  : {inference_times.min():.2f} ms")
        print(f"  Max  : {inference_times.max():.2f} ms")

        # ---- PCA (adaptive weighting) ----
        n_components = 6
        pca = PCA(n_components=n_components, random_state=42)
        compressed = pca.fit_transform(embeddings)

        adaptive_weights = pca.explained_variance_ratio_
        adaptive_weights = adaptive_weights / adaptive_weights.sum()

        # Min-max normalize compressed dims to [0,1] (matches cnn_encoder.py behavior)
        norm_compressed = np.zeros_like(compressed)
        for i in range(n_components):
            col = compressed[:, i]
            lo, hi = col.min(), col.max()
            norm_compressed[:, i] = (col - lo) / (hi - lo) if hi > lo else 0.0

        # ---- Fixed vs Adaptive weighting comparison ----
        fixed_weights = np.array([1/6] * 6)  # naive equal weighting baseline

        adaptive_scores = norm_compressed @ adaptive_weights
        fixed_scores = norm_compressed @ fixed_weights

        correlation = np.corrcoef(adaptive_scores, fixed_scores)[0, 1]
        score_diff = np.abs(adaptive_scores - fixed_scores)

        print()
        print("--- Fixed vs. Adaptive (PCA-variance) Weighting ---")
        print(f"  Adaptive weights : {np.round(adaptive_weights, 4)}")
        print(f"  Fixed weights    : {np.round(fixed_weights, 4)}")
        print(f"  Correlation (adaptive vs fixed scores) : {correlation:.4f}")
        print(f"  Mean |score difference|                : {score_diff.mean():.4f}")
        print(f"  Max |score difference|                  : {score_diff.max():.4f}")

        # ---- Retrieval accuracy: 6-D PCA space vs 512-D full space ----
        recall_mean, recall_std = self.recall_at_k(embeddings, norm_compressed, k=5)

        print()
        print("--- Retrieval Accuracy (Recall@5, 6-D vs 512-D) ---")
        print(f"  Mean Recall@5 : {recall_mean:.4f}")
        print(f"  Std  Recall@5 : {recall_std:.4f}")
        print("  (1.0 = compression perfectly preserves local neighbor structure)")

        # ---- Save results ----
        result_df = pd.DataFrame({
            "image": valid_names,
            "inference_time_ms": inference_times,
            "adaptive_score": adaptive_scores,
            "fixed_score": fixed_scores,
            "score_abs_diff": score_diff,
        })
        result_df["dataset"] = dataset_name

        save_path = self.results_dir / f"encoder_analysis_{dataset_name.lower()}.csv"
        result_df.to_csv(save_path, index=False)

        summary = {
            "dataset": dataset_name,
            "n_images": len(valid_names),
            "device": str(self.device),
            "inference_time_mean_ms": inference_times.mean(),
            "inference_time_std_ms": inference_times.std(),
            "adaptive_fixed_correlation": correlation,
            "adaptive_fixed_mean_abs_diff": score_diff.mean(),
            "recall_at_5_mean": recall_mean,
            "recall_at_5_std": recall_std,
        }

        print()
        print("Saved :", save_path)

        return summary

    # ----------------------------------------------------
    def run(self):

        kitti_summary = self.process("KITTI", self.kitti)
        print()
        uavdt_summary = self.process("UAVDT", self.uavdt)

        summary_df = pd.DataFrame([kitti_summary, uavdt_summary])
        summary_path = self.project / "tables" / "encoder_deep_analysis_summary.csv"
        summary_df.to_csv(summary_path, index=False)

        print()
        print("=" * 60)
        print("Saved summary :", summary_path)
        print("=" * 60)
        print(summary_df.to_string(index=False))


if __name__ == "__main__":
    EncoderDeepAnalysis().run()
