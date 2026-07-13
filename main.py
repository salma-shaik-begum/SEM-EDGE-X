
import importlib.util
from pathlib import Path


class SEMEdgeXSystem:

    def __init__(self):
        self.base = Path("/content/drive/MyDrive/SEM-EDGE-X")
        self.src = self.base / "src"

    def run_module(self, file_name, class_name, run_kwargs=None):

        path = self.src / file_name

        if not path.exists():
            print("[ERROR] Missing module:", path)
            return

        spec = importlib.util.spec_from_file_location(file_name.replace(".py", ""), path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        cls = getattr(module, class_name)
        obj = cls()

        if run_kwargs:
            obj.run(**run_kwargs)
        else:
            obj.run()

    def run_pipeline(self):

        print("=" * 60)
        print("SEM-EDGE-X PIPELINE STARTED")
        print("=" * 60)

        self.run_module("dataset_validator.py", "DatasetValidator")
        self.run_module("preprocessing.py", "ImagePreprocessor")
        self.run_module("semantic_feature_extractor.py", "SemanticFeatureExtractor")  # handcrafted (kept for ablation)
        self.run_module("cnn_encoder.py", "CNNEncoder", run_kwargs={})                # CNN embeddings (new)
        self.run_module("semantic_encoder.py", "SemanticEncoder")                     # now CNN-based
        self.run_module("bayesian_priority.py", "BayesianPriority")
        self.run_module("resource_allocator.py", "ResourceAllocator")
        self.run_module("semantic_router.py", "SemanticRouter")
        self.run_module("network_simulator.py", "NetworkSimulator")     # latency/SNR/energy/throughput
        self.run_module("baselines.py", "BaselineFrameworks")           # Cloud/MEC/DeepSC/AI-Edge comparison (new)
        self.run_module("final_comparison.py", "FinalComparison")       # master table + figures
        self.run_module("multi_agent.py", "MultiAgentCoordinator")      # contract-net load balancing (new)

        print("=" * 60)
        print("PIPELINE COMPLETED")
        print("=" * 60)


if __name__ == "__main__":
    SEMEdgeXSystem().run_pipeline()
