
"""
=========================================================
SEM-EDGE-X Version 3.2 (FIXED)
Cold Start Manager
=========================================================
Coordinates:
- Semantic Memory Bank
- Adaptive Semantic Retrieval
- Adaptive Semantic Fusion
- HITL Integration
- Stability-based Fusion Safety Guard
=========================================================
"""

import time
import numpy as np
import pandas as pd
from pathlib import Path

from semantic_memory_bank import SemanticMemoryBank
from semantic_memory_retrieval import SemanticMemoryRetrieval
from semantic_memory_fusion import AdaptiveSemanticFusion
from hitl_controller import HITLController


class ColdStartManager:

    def __init__(self):

        self.memory = SemanticMemoryBank()
        self.memory.load_memory()

        self.fusion = AdaptiveSemanticFusion()
        self.hitl = HITLController()

        # Adaptive Cold-Start Threshold
        self.fusion_threshold = 0.60

        # Stability threshold for fusion safety guard
        self.stability_threshold = 0.15

        self.project = Path("/content/drive/MyDrive/SEM-EDGE-X")

        self.log_path = (
            self.project / "outputs" / "results" / "cold_start_statistics.csv"
        )

    # ---------------------------------------------------------

    def process(self, image_id, dataset, edge_node, semantic_vector, semantic_score):

        start = time.time()

        cold_start = False
        alpha = 1.0
        avg_similarity = 0.0
        retrieved = 0
        fusion_applied = False
        reason = ""

        # -------------------------------------------------
        # Case 1: Cold-start - memory not ready
        # -------------------------------------------------
        if self.memory.total_embeddings() < 2:

            fused_vector = semantic_vector
            cold_start = True
            reason = "Memory not initialized"

        # -------------------------------------------------
        # Case 2: High confidence -> Skip fusion
        # -------------------------------------------------
        elif semantic_score >= self.fusion_threshold:

            fused_vector = semantic_vector
            alpha = 1.0
            avg_similarity = 0.0
            reason = "Fusion skipped (high confidence)"

        # -------------------------------------------------
        # Case 3: Low confidence -> Retrieve + Fuse
        # -------------------------------------------------
        else:

            retrieval = SemanticMemoryRetrieval(self.memory.get_dataframe())

            topk = retrieval.retrieve(semantic_vector, k=2)
            retrieved = len(topk)

            memory_vector, weights, similarities = self.fusion.weighted_memory_vector(topk)

            alpha, avg_similarity = self.fusion.dynamic_alpha(similarities)

            candidate_fused_vector = self.fusion.fuse(semantic_vector, memory_vector, alpha)

            self.fusion.save_report(topk, weights, similarities, alpha)

            # ================= SAFE FUSION GUARD (STABILITY-BASED) =================
            current_vec = np.array(semantic_vector, dtype=float)
            candidate_vec = np.array(candidate_fused_vector, dtype=float)

            distortion = np.linalg.norm(candidate_vec - current_vec)

            if distortion > self.stability_threshold:
                fused_vector = semantic_vector
                fusion_applied = False
                reason = "Fusion rejected (high vector distortion)"
            else:
                fused_vector = candidate_fused_vector
                fusion_applied = True
                reason = "Adaptive semantic fusion"

        # -------------------------------------------------
        # HITL Integration Layer (called once)
        # -------------------------------------------------
        hitl_result = self.hitl.process(
            semantic_score=semantic_score,
            trust_score=1.0,
            cold_start=cold_start,
            fusion_applied=fusion_applied
        )

        print("HITL RESULT:", hitl_result)

        # -------------------------------------------------
        # Update memory bank
        # -------------------------------------------------
        self.memory.add_embedding(
            image_id=image_id,
            dataset=dataset,
            edge_node=edge_node,
            semantic_vector=fused_vector,
            semantic_score=semantic_score
        )

        self.memory.save_memory()

        elapsed = time.time() - start

        log = pd.DataFrame({
            "image_id": [image_id],
            "dataset": [dataset],
            "semantic_score": [semantic_score],
            "fusion_threshold": [self.fusion_threshold],
            "fusion_applied": [fusion_applied],
            "reason": [reason],
            "cold_start": [cold_start],
            "retrieved_memories": [retrieved],
            "average_similarity": [avg_similarity],
            "dynamic_alpha": [alpha],
            "processing_time_sec": [elapsed]
        })

        if self.log_path.exists():
            previous = pd.read_csv(self.log_path)
            log = pd.concat([previous, log], ignore_index=True)

        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        log.to_csv(self.log_path, index=False)

        return fused_vector
