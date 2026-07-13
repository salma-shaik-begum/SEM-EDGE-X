
"""
=========================================================
SEM-EDGE-X
Cold-Start Experiment Summary
=========================================================
"""

import pandas as pd
from pathlib import Path


class ColdStartSummary:

    def __init__(self):

        self.project = Path("/content/drive/MyDrive/SEM-EDGE-X")

        self.statistics = (
            self.project /
            "outputs" /
            "results" /
            "cold_start_statistics.csv"
        )

    def generate(self):

        if not self.statistics.exists():
            print("Statistics file not found!")
            print(self.statistics)
            return

        df = pd.read_csv(self.statistics)

        total = len(df)

        fused = int(df["fusion_applied"].sum())

        skipped = total - fused

        fusion_rate = 100 * fused / total if total else 0

        avg_score = df["semantic_score"].mean()

        avg_similarity = df[df["fusion_applied"]]["average_similarity"].mean()

        avg_alpha = df[df["fusion_applied"]]["dynamic_alpha"].mean()

        avg_time = df["processing_time_sec"].mean()

        print("="*60)
        print("SEM-EDGE-X Cold Start Summary")
        print("="*60)
        print(f"Total Images          : {total}")
        print(f"Fusion Applied        : {fused}")
        print(f"Fusion Skipped        : {skipped}")
        print(f"Fusion Rate (%)       : {fusion_rate:.2f}")
        print(f"Average Score         : {avg_score:.4f}")
        print(f"Average Similarity    : {avg_similarity:.4f}")
        print(f"Average Alpha         : {avg_alpha:.4f}")
        print(f"Average Time (sec)    : {avg_time:.4f}")
        print("="*60)
