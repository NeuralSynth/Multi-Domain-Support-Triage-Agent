"""Score support_tickets/output.csv against the hand labels in labels.csv.

Usage: python code/evaluate.py [tune|heldout]     (default: heldout)

Labels use the output schema's values. Rows without a status label are skipped.
"""

import csv
import sys

from config import OUTPUT_PATH, ROOT

LABELS_PATH = ROOT / "support_tickets" / "labels.csv"


def score(pairs: list[tuple[dict, dict]]) -> dict:
    """Score (label, output) pairs. Escalation is the positive class. The Brier
    score reads confidence_score as the probability that the status is right."""
    tp = fp = fn = correct = 0
    brier = 0.0
    missed = []
    for label, out in pairs:
        want, got = label["status"] == "escalated", out["status"] == "escalated"
        tp += want and got
        fp += got and not want
        if want and not got:
            fn += 1
            missed.append(label["ticket"])
        correct += want == got
        brier += (float(out["confidence_score"]) - (want == got)) ** 2

    def matches(field):
        labelled = [(l, o) for l, o in pairs if l[field]]
        return sum(l[field] == o[field] for l, o in labelled), len(labelled)

    return {
        "status": (correct, len(pairs)),
        "precision": (tp, tp + fp),
        "recall": (tp, tp + fn),
        "f1": (2 * tp, 2 * tp + fp + fn),
        "missed": missed,
        "product_area": matches("product_area"),
        "request_type": matches("request_type"),
        "brier": brier / len(pairs),
    }


def load_pairs(split: str) -> list[tuple[dict, dict]]:
    with open(LABELS_PATH, encoding="utf-8", newline="") as f:
        labels = list(csv.DictReader(f))
    with open(OUTPUT_PATH, encoding="utf-8", newline="") as f:
        outputs = list(csv.DictReader(f))
    if [l["issue"] for l in labels] != [o["issue"] for o in outputs]:
        sys.exit("labels.csv and output.csv do not list the same tickets in the same order.")
    for label in labels:
        if label["status"] not in ("", "replied", "escalated"):
            sys.exit(f"Ticket {label['ticket']}: invalid status label {label['status']!r}.")
    return [(l, o) for l, o in zip(labels, outputs) if l["split"] == split and l["status"]]


def main():
    split = sys.argv[1] if len(sys.argv) > 1 else "heldout"
    if split not in ("tune", "heldout"):
        sys.exit(__doc__)
    pairs = load_pairs(split)
    if not pairs:
        sys.exit(f"No labelled tickets in the '{split}' split. Fill in {LABELS_PATH} first.")
    result = score(pairs)
    print(f"Split: {split}, {len(pairs)} labelled tickets")
    for name in ("status", "precision", "recall", "f1", "product_area", "request_type"):
        hit, total = result[name]
        print(f"{name:<14}{hit}/{total}" + (f" = {hit / total:.1%}" if total else " (undefined)"))
    print(f"{'brier':<14}{result['brier']:.3f}")
    print(f"Missed escalations (ticket numbers): {', '.join(result['missed']) or 'none'}")


if __name__ == "__main__":
    main()
