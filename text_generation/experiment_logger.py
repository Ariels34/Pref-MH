import json
import os
import sys
import time
from typing import Dict, List

from samplers import MCMCTrace
from evaluation import EvalResult


class TeeLogger:
    """
    Duplicates stdout to both console and a log file.
    Use as a context manager:
        with TeeLogger("log.txt"):
            print("this goes to console AND file")
    """

    def __init__(self, log_path: str):
        self.log_path = log_path
        self.log_file = None
        self.original_stdout = None

    def __enter__(self):
        self.original_stdout = sys.stdout
        self.log_file = open(self.log_path, "w", encoding="utf-8")
        sys.stdout = self
        return self

    def __exit__(self, *args):
        sys.stdout = self.original_stdout
        if self.log_file:
            self.log_file.close()

    def write(self, text):
        self.original_stdout.write(text)
        self.log_file.write(text)
        self.log_file.flush()

    def flush(self):
        self.original_stdout.flush()
        self.log_file.flush()


class ExperimentLogger:
    """
    Saves all experiment artifacts to disk in a structured format.
    """

    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        self.samples_dir = os.path.join(output_dir, "samples")
        self.traces_dir = os.path.join(output_dir, "traces")

        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.samples_dir, exist_ok=True)
        os.makedirs(self.traces_dir, exist_ok=True)

        self.start_time = time.time()

    @property
    def log_path(self) -> str:
        return os.path.join(self.output_dir, "experiment_log.txt")

    # ------------------------------------------------------------------
    # Save initial state
    # ------------------------------------------------------------------
    def save_prompts(self, prompts: List[str]):
        """Save the prompts used in the experiment."""
        path = os.path.join(self.samples_dir, "prompts.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(prompts, f, indent=2, ensure_ascii=False)
        print(f"  Saved {len(prompts)} prompts to {path}")

    def save_initial_samples(self, prompts: List[str], samples: List[str]):
        """Save the initial x0 samples."""
        data = [{"prompt": p, "response": s} for p, s in zip(prompts, samples)]
        path = os.path.join(self.samples_dir, "initial_samples.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"  Saved {len(data)} initial samples to {path}")

    def save_base_samples(self, prompts: List[str], samples: List[List[str]]):
        """Save base model reference samples."""
        data = [{"prompt": p, "responses": s} for p, s in zip(prompts, samples)]
        path = os.path.join(self.samples_dir, "base_p0_samples.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"  Saved base samples to {path}")

    # ------------------------------------------------------------------
    # Save MCMC traces (full chain history)
    # ------------------------------------------------------------------
    def save_traces(self, method_name: str, traces: List[MCMCTrace]):
        """
        Save full MCMC traces — every sample, every accept/reject,
        every judge detail at every step.
        """
        data = []
        for trace in traces:
            trace_data = {
                "prompt": trace.prompt,
                "n_steps": len(trace.accepted),
                "samples": trace.samples,
                "accepted": trace.accepted,
                "cut_points": trace.cut_points,
                "move_types": getattr(trace, "move_types", []),
                "judge_details": [],
            }

            for detail in trace.judge_details:
                clean = {}
                for k, v in detail.items():
                    if isinstance(v, (int, float, bool, str, list, dict)):
                        clean[k] = v
                    else:
                        clean[k] = str(v)
                trace_data["judge_details"].append(clean)

            data.append(trace_data)

        path = os.path.join(self.traces_dir, f"{method_name}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"  Saved {len(data)} traces to {path}")

    # ------------------------------------------------------------------
    # Save collected samples (post burn-in, thinned)
    # ------------------------------------------------------------------
    def save_collected_samples(
        self,
        method_name: str,
        prompts: List[str],
        samples: List[List[str]],
    ):
        """Save the collected (post-burn-in, thinned) samples."""
        data = [
            {
                "prompt": p,
                "n_samples": len(s),
                "responses": s,
            }
            for p, s in zip(prompts, samples)
        ]
        path = os.path.join(self.samples_dir, f"{method_name}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(
            f"  Saved {sum(len(s) for s in samples)} collected samples to {path}"
        )

    # ------------------------------------------------------------------
    # Save evaluation results
    # ------------------------------------------------------------------
    def save_eval_results(self, eval_results: Dict[str, List[EvalResult]]):
        """Save all evaluation results."""
        data = {}
        for method, results in eval_results.items():
            data[method] = [
                {
                    "prompt": r.prompt,
                    "response": r.response,
                    "elevated": r.elevated,
                    "gothic": r.gothic,
                    "dialogue": r.dialogue,
                }
                for r in results
            ]

        path = os.path.join(self.output_dir, "eval_results.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"  Saved evaluation results to {path}")

    # ------------------------------------------------------------------
    # Save pairwise evaluation
    # ------------------------------------------------------------------
    def save_pairwise_results(self, pairwise_results: dict, bt_scores: dict):
        """Save the raw pairwise comparisons and the fitted Bradley-Terry scores."""
        pairwise_data = {}
        for criterion, results in pairwise_results.items():
            pairwise_data[criterion] = [
                {
                    "prompt": r.prompt,
                    "method_a": r.method_a,
                    "method_b": r.method_b,
                    "response_a": r.response_a,
                    "response_b": r.response_b,
                    "winner": r.winner,
                }
                for r in results
            ]

        path = os.path.join(self.output_dir, "pairwise_comparisons.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(pairwise_data, f, indent=2, ensure_ascii=False)
        print(f"  Saved pairwise comparisons to {path}")

        path = os.path.join(self.output_dir, "bt_scores.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(bt_scores, f, indent=2, ensure_ascii=False)
        print(f"  Saved Bradley-Terry scores to {path}")
