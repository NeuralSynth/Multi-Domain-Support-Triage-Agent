import csv

from evaluate import LABELS_PATH, score


def _pair(ticket, want, got, confidence, area=("visa", "visa")):
    return (
        {"ticket": ticket, "status": want, "product_area": area[0], "request_type": ""},
        {"status": got, "confidence_score": confidence, "product_area": area[1], "request_type": "bug"},
    )


def test_score_counts_errors_and_lists_missed_escalations():
    result = score([
        _pair("1", "escalated", "escalated", "1.0"),
        _pair("2", "escalated", "replied", "1.0"),
        _pair("3", "replied", "escalated", "0.5", area=("visa", "claude")),
        _pair("4", "replied", "replied", "0.5"),
    ])
    assert result["status"] == (2, 4)
    assert result["precision"] == (1, 2)
    assert result["recall"] == (1, 2)
    assert result["f1"] == (2, 4)
    assert result["missed"] == ["2"]
    assert result["product_area"] == (3, 4)
    assert result["request_type"] == (0, 0)   # unlabelled fields are not scored
    assert result["brier"] == (0 + 1 + 0.25 + 0.25) / 4


def test_label_file_has_the_fixed_split():
    with open(LABELS_PATH, encoding="utf-8", newline="") as f:
        splits = [row["split"] for row in csv.DictReader(f)]
    assert (splits.count("tune"), splits.count("heldout")) == (60, 29)
