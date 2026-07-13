
from hitl_controller import HITLController

class HITLWrapper:

    def __init__(self):
        self.controller = HITLController()

    def apply(self, semantic_score):
        return self.controller.process(
            semantic_score=semantic_score,
            trust_score=1.0,
            cold_start=False,
            fusion_applied=False
        )
