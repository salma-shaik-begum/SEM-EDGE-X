
import random


"""
=========================================================
SEM-EDGE-X Version 3.2
Adaptive Human-in-the-Loop Controller (AHC)
=========================================================
Coordinates

Human Review Decision Engine
Human Feedback Manager
Dynamic Trust Learning Engine
Semantic Memory Learning Engine

Returns one unified HITL decision object.
=========================================================
"""

from human_review_engine import HumanReviewEngine
from human_feedback_manager import HumanFeedbackManager
from dynamic_trust_engine import DynamicTrustEngine
from semantic_memory_learning import SemanticMemoryLearning


class HITLController:

    def __init__(self):

        self.review_engine = HumanReviewEngine()

        self.feedback_manager = HumanFeedbackManager()

        from dynamic_trust_engine import DynamicTrustEngine
        self.trust_engine = DynamicTrustEngine()

        self.memory_engine = SemanticMemoryLearning()

        print("="*60)
        print("Adaptive HITL Controller Initialized")
        print("="*60)

    # ---------------------------------------------------------

    def process(
            self,
            semantic_score,
            trust_score=1.0,
            cold_start=False,
            fusion_applied=False,
            simulated_feedback=random.choices(["APPROVE","CORRECT","REJECT"], weights=[0.6,0.3,0.1])[0]):

        # ---------------------------------------------
        # Step 1 : Human Review Decision
        # ---------------------------------------------

        review = self.review_engine.evaluate(

            semantic_score=semantic_score,

            trust_score=trust_score,

            cold_start=cold_start,

            fusion_applied=fusion_applied

        )

        result = {

            "review_required": review["review_required"],

            "review_decision": review["decision"],

            "review_reason": review["reasons"],

            "feedback": None,

            "trust_before": trust_score,

            "trust_after": trust_score,

            "memory_action": "NONE",

            "memory_updated": False

        }

        # ---------------------------------------------
        # No Human Needed
        # ---------------------------------------------

        if not review["review_required"]:

            return result

        # ---------------------------------------------
        # Step 2 : Human Feedback
        # ---------------------------------------------

        feedback = self.feedback_manager.process_feedback(
            simulated_feedback
        )

        result["feedback"] = feedback["status"]

        # ---------------------------------------------
        # Step 3 : Trust Learning
        # ---------------------------------------------

        new_trust = self.trust_engine.update_trust(

            trust_score,

            feedback["trust_delta"]

        )

        
        # ================= TRUST FINALIZATION =================
        if new_trust is None:
            new_trust = trust_score

        result["trust_after"] = float(new_trust)
        # ======================================================


        # ---------------------------------------------
        # Step 4 : Memory Learning
        # ---------------------------------------------

        memory = self.memory_engine.decide(

            feedback["status"],

            new_trust

        )

        result["memory_action"] = memory["action"]

        result["memory_updated"] = memory["update_memory"]

        return result
