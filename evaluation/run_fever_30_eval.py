"""Paragraph-level evaluation runner for the 10-passage / 30-claim benchmark."""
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
    with open(os.path.join(current_dir, "fever_synthetic_30.json"), "r", encoding="utf-8") as f:
        passages = json.load(f)

    verdicts = [
        VerificationVerdict.SUPPORTED.value,
        VerificationVerdict.CONTRADICTED.value,
        VerificationVerdict.INSUFFICIENT_EVIDENCE.value,
    ]
    label_norm = {
        "SUPPORTED": VerificationVerdict.SUPPORTED.value,
        "CONTRADICTED": VerificationVerdict.CONTRADICTED.value,
        "NOT SUFFICIENT INFO": VerificationVerdict.INSUFFICIENT_EVIDENCE.value,
        "INSUFFICIENT_EVIDENCE": VerificationVerdict.INSUFFICIENT_EVIDENCE.value,
    }

    confusion = {gt: {p: 0 for p in verdicts} for gt in verdicts}
    gt_totals = {gt: 0 for gt in verdicts}
    total_expected = 0
    total_extracted = 0
    exact_split = 0
    correct = 0

    print("=" * 85)
    print(" VeriGraph 10-Passage / 30-Claim Paragraph-Level Evaluation")
    print("=" * 85)

    for p in passages:
        passage_text = p["passage"]
        expected_claims = p["claims"]
        total_expected += len(expected_claims)

        t0 = time.time()
        res = verify_text(VerificationRequest(text=passage_text))
        dt = time.time() - t0

        extracted_count = len(res.results)
        total_extracted += extracted_count
        if extracted_count == len(expected_claims):
            exact_split += 1

        print(f"\n[{p['passage_id']}] Topic: {p['topic']} | Extracted {extracted_count}/{len(expected_claims)} claims ({dt:.2f}s)")

        for idx, gt_item in enumerate(expected_claims):
            gt = label_norm[gt_item["label"]]
            gt_totals[gt] += 1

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
                print(f"  - [{status}] {gt_item['claim_id']} | GT={gt} | Pred={pred} | \"{r.claim_text}\"")
                print(f"           TF-IDF={tfidf:.4f}, BM25={bm25:.4f}, Combined={comb:.4f}, Align={r.alignment.alignment_score:.3f}")
            else:
                confusion[gt][VerificationVerdict.INSUFFICIENT_EVIDENCE.value] += 1
                print(f"  - [MISS] {gt_item['claim_id']} | GT={gt} | Not extracted: \"{gt_item['claim']}\"")

    print("\n" + "=" * 85)
    print(f" Passage Decomposition Exact Count Match: {exact_split}/{len(passages)}")
    print(f" Total Claims Extracted: {total_extracted}/{total_expected}")
    print(f" End-to-End Claim Accuracy: {correct}/{total_expected} ({correct/total_expected*100:.2f}%)")
    print("\n Ground Truth Totals:")
    for gt in verdicts:
        print(f"   - {gt:<22}: {gt_totals[gt]}")
    print("\n Confusion Matrix (with Actual GT Totals):")
    print(f"{'':>32} | " + " | ".join(f"{v[:10]:>10}" for v in verdicts))
    for gt in verdicts:
        row_label = f"Actual {gt} ({gt_totals[gt]})"
        print(f"{row_label:>32} | " + " | ".join(f"{confusion[gt][p]:>10}" for p in verdicts))
    print("=" * 85)


if __name__ == "__main__":
    main()
