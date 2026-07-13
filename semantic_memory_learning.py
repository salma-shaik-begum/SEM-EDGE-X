
"""
=========================================================
SEM-EDGE-X Version 3.2
Semantic Memory Learning Engine (SMLE)
=========================================================
Purpose:
    Decides whether validated semantic knowledge
    should be incorporated into the Semantic
    Memory Bank.
=========================================================
"""

class SemanticMemoryLearning:

    def __init__(
            self,
            approval_threshold=0.70,
            correction_threshold=0.50):

        self.approval_threshold = approval_threshold
        self.correction_threshold = correction_threshold

        print("="*60)
        print("Semantic Memory Learning Engine Initialized")
        print("="*60)

    # -----------------------------------------------------

    def decide(
            self,
            feedback,
            trust_score):

        feedback = feedback.upper()

        decision = {

            "update_memory": False,

            "action": "IGNORE",

            "reason": ""

        }

        # -----------------------------------------

        if feedback == "APPROVE":

            if trust_score >= self.approval_threshold:

                decision["update_memory"] = True
                decision["action"] = "STORE_VERIFIED_MEMORY"
                decision["reason"] = "Approved with high trust"

            else:

                decision["reason"] = "Trust below approval threshold"

        # -----------------------------------------

        elif feedback == "CORRECT":

            if trust_score >= self.correction_threshold:

                decision["update_memory"] = True
                decision["action"] = "REPLACE_MEMORY"
                decision["reason"] = "Human corrected semantic representation"

            else:

                decision["reason"] = "Trust below correction threshold"

        # -----------------------------------------

        elif feedback == "REJECT":

            decision["update_memory"] = False
            decision["action"] = "IGNORE"

            decision["reason"] = "Rejected by human reviewer"

        else:

            decision["reason"] = "Unknown feedback"

        return decision
