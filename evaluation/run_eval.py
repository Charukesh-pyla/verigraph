"""Automated Benchmark Evaluation Runner for VeriGraph.
Evaluates VeriGraph against standard factual verification & hallucination benchmarks,
calculating Accuracy, Precision, Recall, Macro-F1, and Confusion Matrix.
"""
import sys
import os
import json
import time
from typing import List, Dict, Any
from collections import defaultdict

# Add backend directory to path for direct in-process evaluation
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
backend_path = os.path.join(project_root, "backend")
if backend_path not in sys.path:
    sys.path.insert(0, backend_path)

from app.api.routes import verify_text
from app.models.schemas import VerificationRequest, VerificationVerdict


def load_benchmark(file_path: str) -> List[Dict[str, Any]]:
    """Load evaluation dataset from JSON."""
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def evaluate_dataset(
    dataset: List[Dict[str, Any]], 
    save_output: bool = True
) -> Dict[str, Any]:
    """Run VeriGraph pipeline across all benchmark items and compute classification metrics."""
    print("=" * 80)
    print(" VeriGraph Benchmark Evaluation Suite")
    print(f" Total Benchmark Test Cases: {len(dataset)}")
    print("=" * 80)

    verdicts = [
        VerificationVerdict.SUPPORTED.value,
        VerificationVerdict.CONTRADICTED.value,
        VerificationVerdict.INSUFFICIENT_EVIDENCE.value,
    ]

    confusion_matrix = {gt: {pred: 0 for pred in verdicts} for gt in verdicts}
    eval_records = []
    correct_count = 0
    total_time = 0.0

    for i, item in enumerate(dataset, 1):
        item_id = item["id"]
        text = item["llm_response"]
        ground_truth = item["ground_truth_verdict"]
        domain = item.get("domain", "General")

        print(f"\n[{i}/{len(dataset)}] Testing: {item_id} | Domain: {domain}")
        print(f"      Text: \"{text}\"")
        print(f"      Expected Ground Truth: {ground_truth}")

        start_t = time.time()
        try:
            req = VerificationRequest(text=text)
            response = verify_text(req)
            elapsed = time.time() - start_t
            total_time += elapsed

            # Pick overall verdict (or dominant verdict among decomposed claims)
            pred_verdicts = [res.verdict.value for res in response.results]
            
            # If any claim is CONTRADICTED, the response has a hallucination -> CONTRADICTED
            if VerificationVerdict.CONTRADICTED.value in pred_verdicts:
                predicted = VerificationVerdict.CONTRADICTED.value
            elif all(v == VerificationVerdict.SUPPORTED.value for v in pred_verdicts):
                predicted = VerificationVerdict.SUPPORTED.value
            else:
                predicted = VerificationVerdict.INSUFFICIENT_EVIDENCE.value

            is_correct = (predicted == ground_truth)
            if is_correct:
                correct_count += 1
                status_str = " [PASS]"
            else:
                status_str = " [FAIL]"

            print(f"      Predicted Verdict:     {predicted} ({status_str}) in {elapsed:.2f}s")
            if not is_correct:
                print(f"      Explanation: {response.results[0].explanation if response.results else 'N/A'}")

            confusion_matrix[ground_truth][predicted] += 1

            eval_records.append({
                "id": item_id,
                "text": text,
                "ground_truth": ground_truth,
                "predicted": predicted,
                "is_correct": is_correct,
                "latency_seconds": round(elapsed, 3),
                "claims_count": len(response.results),
                "explanation": response.results[0].explanation if response.results else "",
            })

        except Exception as e:
            print(f"      ERROR during evaluation: {e}")
            confusion_matrix[ground_truth][VerificationVerdict.INSUFFICIENT_EVIDENCE.value] += 1
            eval_records.append({
                "id": item_id,
                "text": text,
                "ground_truth": ground_truth,
                "predicted": "ERROR",
                "is_correct": False,
                "error": str(e),
            })

    # Compute Metrics
    total = len(dataset)
    accuracy = (correct_count / total) if total > 0 else 0.0

    class_metrics = {}
    f1_scores = []

    for v in verdicts:
        tp = confusion_matrix[v][v]
        fp = sum(confusion_matrix[gt][v] for gt in verdicts if gt != v)
        fn = sum(confusion_matrix[v][pred] for pred in verdicts if pred != v)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        f1_scores.append(f1)

        class_metrics[v] = {
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
        }

    macro_f1 = sum(f1_scores) / len(f1_scores) if f1_scores else 0.0

    # Summary Display
    print("\n" + "=" * 80)
    print(" EVALUATION RESULTS & CLASSIFICATION REPORT")
    print("=" * 80)
    print(f" Total Evaluated: {total}")
    print(f" Overall Accuracy: {accuracy * 100:.2f}% ({correct_count}/{total})")
    print(f" Macro F1-Score:   {macro_f1:.4f}")
    print(f" Average Latency:  {(total_time / total):.2f}s per item\n")

    print("-" * 75)
    print(f"{'Class':<25} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10} | {'Support':<8}")
    print("-" * 75)
    for v in verdicts:
        m = class_metrics[v]
        support = sum(confusion_matrix[v].values())
        print(f"{v:<25} | {m['precision']:<10.4f} | {m['recall']:<10.4f} | {m['f1_score']:<10.4f} | {support:<8}")
    print("-" * 75)

    print("\n Confusion Matrix:")
    print(f"{'':>25} | " + " | ".join(f"{v[:10]:>10}" for v in verdicts))
    for gt in verdicts:
        row = [f"{confusion_matrix[gt][pred]:>10}" for pred in verdicts]
        print(f"{'Actual ' + gt:>25} | " + " | ".join(row))
    print("=" * 80)

    results_payload = {
        "benchmark_file": os.path.basename(current_dir),
        "total_instances": total,
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "class_metrics": class_metrics,
        "confusion_matrix": confusion_matrix,
        "detailed_results": eval_records,
    }

    if save_output:
        out_path = os.path.join(current_dir, "eval_results.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results_payload, f, indent=2)
        print(f"\n Detailed evaluation report saved to: {out_path}\n")

    return results_payload


if __name__ == "__main__":
    benchmark_path = os.path.join(current_dir, "benchmark_dataset.json")
    if not os.path.exists(benchmark_path):
        print(f"Error: Could not locate benchmark dataset at {benchmark_path}")
        sys.exit(1)

    data = load_benchmark(benchmark_path)
    evaluate_dataset(data)
