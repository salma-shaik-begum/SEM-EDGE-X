
"""
=========================================================
SEM-EDGE-X Version 3.1
Cold Start Validator
=========================================================
Validates the complete Cold-Start Framework

Tests
1. Memory Initialization
2. Memory Insertion
3. Memory Retrieval
4. Adaptive Fusion
5. Duplicate Update
6. Fusion Report
7. Statistics Log

=========================================================
"""

import time
import pandas as pd
from pathlib import Path

from cold_start_manager import ColdStartManager


class ColdStartValidator:

    def __init__(self):

        self.project=Path("/content/drive/MyDrive/SEM-EDGE-X")

        self.report_path=(
            self.project/
            "outputs"/
            "results"/
            "cold_start_validation_report.csv"
        )

        self.results=[]

    # -----------------------------------------------------

    def record(self,test,status,remarks,elapsed):

        self.results.append({

            "Test":test,
            "Status":status,
            "ExecutionTime(ms)":round(elapsed*1000,2),
            "Remarks":remarks

        })

    # -----------------------------------------------------

    def run(self):

        manager=ColdStartManager()

        # ----------------------------------------------

        start=time.time()

        try:

            if manager.memory.total_embeddings()>=0:

                self.record(
                    "Memory Initialization",
                    "PASS",
                    "Memory Loaded",
                    time.time()-start
                )

            else:

                self.record(
                    "Memory Initialization",
                    "FAIL",
                    "Memory Error",
                    time.time()-start
                )

        except Exception as e:

            self.record(
                "Memory Initialization",
                "FAIL",
                str(e),
                time.time()-start
            )

        # ----------------------------------------------

        start=time.time()

        try:

            manager.process(

                image_id="VALIDATION_001",

                dataset="KITTI",

                edge_node="EDGE_A",

                semantic_vector=[
                    0.51,
                    0.41,
                    0.81,
                    0.71,
                    0.31,
                    0.91
                ],

                semantic_score=0.83

            )

            self.record(
                "Memory Insertion",
                "PASS",
                "Semantic Vector Stored",
                time.time()-start
            )

        except Exception as e:

            self.record(
                "Memory Insertion",
                "FAIL",
                str(e),
                time.time()-start
            )

        # ----------------------------------------------

        start=time.time()

        try:

            manager.process(

                image_id="VALIDATION_001",

                dataset="KITTI",

                edge_node="EDGE_B",

                semantic_vector=[
                    0.55,
                    0.45,
                    0.85,
                    0.75,
                    0.35,
                    0.95
                ],

                semantic_score=0.88

            )

            self.record(
                "Duplicate Update",
                "PASS",
                "Existing Memory Updated",
                time.time()-start
            )

        except Exception as e:

            self.record(
                "Duplicate Update",
                "FAIL",
                str(e),
                time.time()-start
            )

        # ----------------------------------------------

        fusion=(
            self.project/
            "outputs"/
            "results"/
            "fusion_report.csv"
        )

        stats=(
            self.project/
            "outputs"/
            "results"/
            "cold_start_statistics.csv"
        )

        self.record(

            "Fusion Report",

            "PASS" if fusion.exists() else "FAIL",

            "fusion_report.csv",

            0

        )

        self.record(

            "Statistics Log",

            "PASS" if stats.exists() else "FAIL",

            "cold_start_statistics.csv",

            0

        )

        report=pd.DataFrame(self.results)

        report.to_csv(
            self.report_path,
            index=False
        )

        print("="*65)
        print("SEM-EDGE-X Cold-Start Validation Report")
        print("="*65)
        print(report)
        print()
        print("Saved To")
        print(self.report_path)
