# SEM-EDGE-X Software Architecture

## Overview

SEM-EDGE-X is a modular semantic edge intelligence framework designed for
autonomous 6G vehicular and UAV communication networks.

The software follows a seven-stage semantic communication pipeline where each
module performs an independent task while interacting through standardized
inputs and outputs.

--------------------------------------------------------------------

SYSTEM PIPELINE

Input Images
      │
      ▼
Dataset Loader
      │
      ▼
Dataset Validator
      │
      ▼
Image Preprocessing
      │
      ▼
Semantic Feature Extraction
      │
      ▼
CNN Semantic Encoder
      │
      ▼
Bayesian Semantic Priority
      │
      ▼
Semantic Memory Bank
      │
      ▼
Semantic Memory Learning
      │
      ▼
Semantic Memory Retrieval
      │
      ▼
Semantic Memory Fusion
      │
      ▼
Adaptive Semantic Router
      │
      ▼
Predictive Resource Allocation
      │
      ▼
Dynamic Trust Engine
      │
      ▼
Human-in-the-Loop Controller
      │
      ▼
Multi-Agent Coordination
      │
      ▼
Network Simulator
      │
      ▼
Baseline Comparison
      │
      ▼
Statistical Analysis
      │
      ▼
Figures / Tables / Results

--------------------------------------------------------------------

DIRECTORY STRUCTURE

src/
figures/
tables/
statistics/
outputs/
models/
datasets/
docs/
notebooks/

--------------------------------------------------------------------

SOURCE MODULES

1. dataset_loader.py
Purpose:
Loads KITTI and UAVDT datasets.

Outputs:
Validated dataset paths.

--------------------------------------------------------------------

2. dataset_validator.py

Purpose:
Checks dataset completeness and integrity.

--------------------------------------------------------------------

3. preprocessing.py

Purpose:
Image resizing, normalization and preprocessing.

Output Image Size:
224 × 224

--------------------------------------------------------------------

4. semantic_feature_extractor.py

Purpose:
Extracts semantic visual descriptors from input images.

--------------------------------------------------------------------

5. cnn_encoder.py

Purpose:
CNN-based semantic embedding generation.

--------------------------------------------------------------------

6. semantic_encoder.py

Purpose:
Produces compressed semantic representations used by the communication
framework.

--------------------------------------------------------------------

7. bayesian_priority.py

Purpose:
Computes Bayesian semantic priority and uncertainty estimates.

--------------------------------------------------------------------

8. semantic_memory_bank.py

Purpose:
Stores semantic representations and metadata.

--------------------------------------------------------------------

9. semantic_memory_learning.py

Purpose:
Updates semantic memory with newly learned embeddings.

--------------------------------------------------------------------

10. semantic_memory_retrieval.py

Purpose:
Retrieves relevant semantic memories.

--------------------------------------------------------------------

11. semantic_memory_fusion.py

Purpose:
Combines retrieved semantic memories with current observations.

--------------------------------------------------------------------

12. semantic_router.py

Purpose:
Adaptive semantic-aware routing.

--------------------------------------------------------------------

13. resource_allocator.py

Purpose:
Predictive edge resource allocation.

--------------------------------------------------------------------

14. dynamic_trust_engine.py

Purpose:
Computes trust scores for semantic routing decisions.

--------------------------------------------------------------------

15. hitl_controller.py

Purpose:
Human-in-the-loop validation and intervention.

--------------------------------------------------------------------

16. human_feedback_manager.py

Purpose:
Stores and manages human feedback.

--------------------------------------------------------------------

17. human_review_engine.py

Purpose:
Human review workflow.

--------------------------------------------------------------------

18. multi_agent.py

Purpose:
Distributed multi-agent coordination.

--------------------------------------------------------------------

19. network_simulator.py

Purpose:
Simulates semantic communication over the network.

--------------------------------------------------------------------

20. sumo_mobility.py

Purpose:
Vehicle mobility simulation.

--------------------------------------------------------------------

21. uav_mobility.py

Purpose:
UAV mobility simulation.

--------------------------------------------------------------------

22. baselines.py

Purpose:
Implements Cloud, MEC, DeepSC and AI-Edge baseline methods.

--------------------------------------------------------------------

23. final_comparison.py

Purpose:
Generates comparative performance analysis.

--------------------------------------------------------------------

24. statistical_analysis.py

Purpose:
Performs ANOVA, confidence intervals, Tukey HSD and statistical testing.

--------------------------------------------------------------------

25. pareto_analysis.py

Purpose:
Multi-objective Pareto evaluation.

--------------------------------------------------------------------

26. ablation_comparison.py

Purpose:
Component ablation experiments.

--------------------------------------------------------------------

27. burst_ablation.py

Purpose:
Burst-load evaluation under stress conditions.

--------------------------------------------------------------------

28. evaluator.py

Purpose:
Overall experiment evaluation.

--------------------------------------------------------------------

29. main.py

Purpose:
Complete SEM-EDGE-X execution pipeline.

--------------------------------------------------------------------

EXECUTION ORDER

python src/main.py

or

dataset_loader.py

↓

dataset_validator.py

↓

preprocessing.py

↓

semantic_feature_extractor.py

↓

semantic_encoder.py

↓

bayesian_priority.py

↓

semantic_memory modules

↓

semantic_router.py

↓

resource_allocator.py

↓

dynamic_trust_engine.py

↓

HITL

↓

multi_agent.py

↓

network_simulator.py

↓

baselines.py

↓

final_comparison.py

↓

statistical_analysis.py

--------------------------------------------------------------------

GENERATED OUTPUTS

CSV Files

Performance Tables

Statistical Reports

Figures

Ablation Results

Baseline Comparisons

Semantic Memory Files

Confidence Intervals

ANOVA Reports

Tukey HSD Reports

--------------------------------------------------------------------

Framework Version

SEM-EDGE-X Version 1.0.0

Author

Shaik Salma Begum

ORCID

https://orcid.org/0009-0009-7776-0001

License

MIT License
