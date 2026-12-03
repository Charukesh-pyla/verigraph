"""FEVER 25-claim evaluation runner with TF-IDF / BM25 score diagnostics."""
import sys
import os
import json
import time

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
backend_path = os.path.join(project_root, "backend")
if backend_path not in sys.path:
    sys.path.insert(0, backend_path)

from app.api.routes import verify_text
from app.models.schemas import VerificationRequest, VerificationVerdict


def main():
    with open(os.path.join(current_dir, "fever_sample.json"), "r", encoding="utf-8") as f:
        data = json.load(f)

    verdicts = [
        VerificationVerdict.SUPPORTED.value,
        VerificationVerdict.CONTRADICTED.value,
        VerificationVerdict.INSUFFICIENT_EVIDENCE.value,
    ]
    label_norm = {
        "SUPPORTED": VerificationVerdict.SUPPORTED.value,
        "CONTRADICTED": VerificationVerdict.CONTRADICTED.value,
        "INSUFFICIENT_EVIDENCE": VerificationVerdict.INSUFFICIENT_EVIDENCE.value,
    }

    confusion = {gt: {p: 0 for p in verdicts} for gt in verdicts}
    records = []
    correct = 0
    total = 0

    print("=" * 80)
    print(" VeriGraph FEVER 25-Claim Diagnostic Evaluation")
    print("=" * 80)

    for p in data["passages"]:
        for item in p["atomic_claims"]:
            total += 1
            claim_text = item["claim"]
            gt = label_norm[item["label"]]
            t0 = time.time()
            res = verify_text(VerificationRequest(text=claim_text))
            dt = time.time() - t0

            r0 = res.results[0]
            pred = r0.verdict.value
            ok = (pred == gt)
            if ok:
                correct += 1
            confusion[gt][pred] += 1

            tfidf = r0.top_evidence.tfidf_score if r0.top_evidence else 0.0
            bm25 = r0.top_evidence.bm25_score if r0.top_evidence else 0.0
            comb = r0.top_evidence.combined_score if r0.top_evidence else 0.0

            status = "PASS" if ok else "FAIL"
            print(f"[{total:02d}/25] [{status}] {p['topic']} | GT={gt} | Pred={pred}")
            print(f"       Claim: {claim_text}")
            print(f"       Scores -> TF-IDF={tfidf:.4f}, BM25={bm25:.4f}, Combined={comb:.4f}, Align={r0.alignment.alignment_score:.3f} ({dt:.2f}s)")
            if not ok:
                print(f"       Reason: {r0.explanation[:220]}")

            records.append({
                "fever_id": item["fever_id"],
                "topic": p["topic"],
                "claim": claim_text,
                "ground_truth": gt,
                "predicted": pred,
                "correct": ok,
                "tfidf_score": tfidf,
                "bm25_score": bm25,
                "combined_score": comb,
                "alignment_score": r0.alignment.alignment_score,
                "explanation": r0.explanation,
            })

    print("\n" + "=" * 80)
    print(f" Accuracy: {correct}/{total} ({correct/total*100:.2f}%)")
    print(" Confusion Matrix:")
    print(f"{'':>25} | " + " | ".join(f"{v[:10]:>10}" for v in verdicts))
    for gt in verdicts:
        print(f"{'Actual ' + gt:>25} | " + " | ".join(f"{confusion[gt][p]:>10}" for p in verdicts))
    print("=" * 80)

    out_path = os.path.join(current_dir, "fever_eval_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"accuracy": correct / total, "confusion_matrix": confusion, "records": records}, f, indent=2)
    print(f"Saved detailed results to {out_path}")


if __name__ == "__main__":
    main()
