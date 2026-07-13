import time, numpy as np, pandas as pd
from scipy import stats
from semantic_encoder import SemanticEncoder

class Evaluator:
    def __init__(self, runs=3, input_size=(224,224)):
        self.runs = runs
        self.input_size = input_size
        self.results = []

    def run_experiment(self, dataset, filename):
        encoder = SemanticEncoder()
        accs, latencies = [], []

        for r in range(self.runs):
            start = time.perf_counter()
            encoder.process(filename, dataset)
            latency = (time.perf_counter() - start) * 1000  # ms
            latencies.append(latency)

            df = pd.read_csv(encoder.output / filename.replace("_cnn_features", "_encoded"))
            acc = np.mean(df["enhanced_semantic_score"])
            accs.append(acc)

        ci_low, ci_high = stats.t.interval(
            0.95, len(accs)-1, loc=np.mean(accs), scale=stats.sem(accs)
        )

        # Paired t-test: enhanced vs initial
        df = pd.read_csv(encoder.output / filename.replace("_cnn_features", "_encoded"))
        t_stat, p_val = stats.ttest_rel(df["enhanced_semantic_score"], df["initial_semantic_score"])

        self.results.append({
            "Encoder": "ResNet18+PCA+ColdStart",
            "Dataset": dataset,
            "Input Size": f"{self.input_size}",
            "Semantic Accuracy (%)": round(np.mean(accs)*100,2),
            "Latency (ms)": round(np.mean(latencies),2),
            "95% CI": f"[{round(ci_low*100,2)}, {round(ci_high*100,2)}]",
            "Runs": self.runs,
            "p-value": round(p_val,4)
        })

    def summary_table(self):
        df = pd.DataFrame(self.results)
        print(df.to_markdown(index=False))
        return df
