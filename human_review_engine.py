
"""
=========================================================
SEM-EDGE-X Version 3.2
Human Review Decision Engine (HRDE)
=========================================================
Purpose:
    Selectively invokes Human-in-the-Loop (HITL)
    based on semantic confidence, trust,
    cold-start status, and fusion outcome.
=========================================================
"""

import pandas as pd


class HumanReviewEngine:

    def __init__(
            self,
            semantic_threshold=0.60,
            trust_threshold=0.70):

        self.semantic_threshold = semantic_threshold
        self.trust_threshold = trust_threshold

        print("=" * 60)
        print("Human Review Decision Engine Initialized")
        print("=" * 60)

    # -----------------------------------------------------

    def evaluate(
            self,
            semantic_score,
            trust_score,
            cold_start,
            fusion_applied):

        reasons = []

        review_required = False

        if semantic_score < self.semantic_threshold:
            review_required = True
            reasons.append("Low semantic confidence")

        if trust_score < self.trust_threshold:
            review_required = True
            reasons.append("Low trust score")

        if cold_start:
            review_required = True
            reasons.append("Cold-start detected")

        if not fusion_applied:
            review_required = True
            reasons.append("Fusion rejected/skipped")

        if review_required:

            decision = "HUMAN_REVIEW_REQUIRED"

        else:

            decision = "AUTO_ACCEPT"

        return {

            "decision": decision,

            "review_required": review_required,

            "reasons": "; ".join(reasons)

        }
