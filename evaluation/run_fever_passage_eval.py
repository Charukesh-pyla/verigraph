"""End-to-end paragraph-level FEVER evaluation: tests ClaimDecomposer + full verification pipeline."""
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
    total_expected_claims = 0
    total_extracted_claims = 0
    exact_split_passages = 0
    correct = 0

    print("=" * 80)
    print(" VeriGraph FEVER Paragraph-Level End-to-End Evaluation")
    print("=" * 80)

    for p in data["passages"]:
        passage_text = p["passage"]
        expected_claims = p["atomic_claims"]
        total_expected_claims += len(expected_claims)

        t0 = time.time()
        res = verify_text(VerificationRequest(text=passage_text))
        dt = time.time() - t0

        extracted_count = len(res.results)
        total_extracted_claims += extracted_count
        split_ok = (extracted_count == len(expected_claims))
        if split_ok:
            exact_split_passages += 1

        print(f"\n[Passage {p['id']:02d}/10] Topic: {p['topic']} | Extracted {extracted_count}/{len(expected_claims)} claims ({dt:.2f}s)")
        print(f"  Input: \"{passage_text}\"")

        for idx, gt_item in enumerate(expected_claims):
            gt = label_norm[gt_item["label"]]
            if idx < len(res.results):
                r = res.results[idx]
                pred = r.verdict.value
                ok = (pred == gt)
                if ok:
                    correct += 1
                confusion[gt][pred] += 1
                tfidf = r.top_evidence.tfidf_score if r.top_evidence else 0.0
                bm25 = r.top_evidence.bm25_score if r.top_evidence else 0.0
                comb = r.top_evidence.combined_score if r.top_evidence else 0.0
                status = "PASS" if ok else "FAIL"
                print(f"    - [{status}] GT={gt} | Pred={pred} | Extracted: \"{r.claim_text}\"")
                print(f"             TF-IDF={tfidf:.4f}, BM25={bm25:.4f}, Combined={comb:.4f}, Align={r.alignment.alignment_score:.3f}")
            else:
                confusion[gt][VerificationVerdict.INSUFFICIENT_EVIDENCE.value] += 1
                print(f"    - [MISS] GT={gt} | Not extracted: \"{gt_item['claim']}\"")

    print("\n" + "=" * 80)
    print(f" Passage Decomposition Exact Count Match: {exact_split_passages}/10")
    print(f" Total Claims Extracted: {total_extracted_claims}/{total_expected_claims}")
    print(f" End-to-End Claim Accuracy: {correct}/{total_expected_claims} ({correct/total_expected_claims*100:.2f}%)")
    print(" Confusion Matrix:")
    print(f"{'':>25} | " + " | ".join(f"{v[:10]:>10}" for v in verdicts))
    for gt in verdicts:
        print(f"{'Actual ' + gt:>25} | " + " | ".join(f"{confusion[gt][p]:>10}" for p in verdicts))
    print("=" * 80)


if __name__ == "__main__":
    main()
