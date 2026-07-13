
"""
=========================================================
SEM-EDGE-X Version 3.2
Human Feedback Manager (HFM)
=========================================================
Purpose:
    Converts Human Feedback into
    Trust Learning and Memory Updates.
=========================================================
"""

class HumanFeedbackManager:

    def __init__(self):

        print("="*60)
        print("Human Feedback Manager Initialized")
        print("="*60)

    # -----------------------------------------------------

    def process_feedback(
            self,
            feedback):

        feedback = feedback.upper()

        result = {

            "validated": False,

            "trust_delta": 0.0,

            "memory_update": False,

            "status": feedback

        }

        # ------------------------------------------

        if feedback == "APPROVE":

            result["validated"] = True
            result["trust_delta"] = +0.10
            result["memory_update"] = True

        elif feedback == "CORRECT":

            result["validated"] = True
            result["trust_delta"] = -0.20
            result["memory_update"] = True

        elif feedback == "REJECT":

            result["validated"] = False
            result["trust_delta"] = -0.30
            result["memory_update"] = False

        else:

            result["status"] = "UNKNOWN"

        return result
