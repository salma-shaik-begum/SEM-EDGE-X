
"""
=========================================================
SEM-EDGE-X Version 3.1
Semantic Memory Bank (Production Version)
=========================================================
Stores semantic embeddings for Adaptive Cold-Start Fusion.
Supports:
    ✓ Unique Memory IDs
    ✓ Duplicate Detection
    ✓ Persistent Storage
=========================================================
"""

import pandas as pd
from pathlib import Path
from datetime import datetime


class SemanticMemoryBank:

    def __init__(self):

        self.project = Path("/content/drive/MyDrive/SEM-EDGE-X")

        self.memory_path = (
            self.project /
            "outputs" /
            "results" /
            "semantic_memory.csv"
        )

        self.columns = [

            "memory_id",

            "image_id",
            "dataset",
            "edge_node",

            "mean",
            "std",
            "gradient",
            "edge",
            "laplacian",
            "entropy",

            "semantic_score",
            "confidence",
            "trust_score",

            "timestamp"

        ]

        self.memory = pd.DataFrame(columns=self.columns)

        self.next_memory_id = 1

        self.memory_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        print("="*60)
        print("SEM-EDGE-X Semantic Memory Bank")
        print("="*60)

    # ---------------------------------------------------------

    def total_embeddings(self):

        return len(self.memory)

    # ---------------------------------------------------------

    def get_dataframe(self):

        return self.memory.copy()

    # ---------------------------------------------------------

    def add_embedding(
            self,
            image_id,
            dataset,
            edge_node,
            semantic_vector,
            semantic_score,
            confidence=1.0,
            trust_score=1.0):

        duplicate = (

            (self.memory["image_id"] == image_id) &

            (self.memory["dataset"] == dataset)

        )

        # -----------------------------------------------------
        # Update Existing Record
        # -----------------------------------------------------

        if duplicate.any():

            idx = self.memory[duplicate].index[0]

            self.memory.loc[idx,
                [
                    "edge_node",
                    "mean",
                    "std",
                    "gradient",
                    "edge",
                    "laplacian",
                    "entropy",
                    "semantic_score",
                    "confidence",
                    "trust_score",
                    "timestamp"
                ]
            ] = [

                edge_node,

                float(semantic_vector[0]),
                float(semantic_vector[1]),
                float(semantic_vector[2]),
                float(semantic_vector[3]),
                float(semantic_vector[4]),
                float(semantic_vector[5]),

                float(semantic_score),
                float(confidence),
                float(trust_score),

                datetime.now()

            ]

            return

        # -----------------------------------------------------
        # Insert New Record
        # -----------------------------------------------------

        self.memory.loc[len(self.memory)] = [

            self.next_memory_id,

            image_id,
            dataset,
            edge_node,

            float(semantic_vector[0]),
            float(semantic_vector[1]),
            float(semantic_vector[2]),
            float(semantic_vector[3]),
            float(semantic_vector[4]),
            float(semantic_vector[5]),

            float(semantic_score),
            float(confidence),
            float(trust_score),

            datetime.now()

        ]

        self.next_memory_id += 1

    # ---------------------------------------------------------

    def save_memory(self):

        self.memory.to_csv(
            self.memory_path,
            index=False
        )

        print()

        print("Semantic Memory Saved")

        print(self.memory_path)

    # ---------------------------------------------------------

    def load_memory(self):

        if self.memory_path.exists():

            self.memory = pd.read_csv(
                self.memory_path
            )

            if len(self.memory) > 0:

                self.next_memory_id = (

                    int(
                        self.memory["memory_id"].max()
                    ) + 1

                )

            else:

                self.next_memory_id = 1

            print()

            print(

                "Loaded",

                len(self.memory),

                "Memory Records"

            )

    # ---------------------------------------------------------

    def clear_memory(self):

        self.memory = pd.DataFrame(
            columns=self.columns
        )

        self.next_memory_id = 1

        print("Memory Cleared")
