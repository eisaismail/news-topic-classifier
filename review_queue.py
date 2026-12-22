"""Run python review_queue.py from the repository root. No retraining required."""
import csv
from pathlib import Path


def summarize(rows, model, percent):
    """Allocate review capacity by low confidence, breaking ties by source ID."""
    ranked = []
    for row in rows:
        score = float(row[model + "_score"])
        truth, pred = int(row["label"]), int(row[model + "_prediction"])
        if not 0 <= score <= 1 or min(pred, truth) < 0 or max(pred, truth) > 3:
            raise ValueError("Invalid prediction")
        ranked.append((score, int(row["row_id"]), pred != truth))
    n = len(ranked)
    if not n or len({r[1] for r in ranked}) != n or not 0 <= percent < 100:
        raise ValueError("Require unique rows and a review budget below 100%")
    ranked.sort()
    k = n * percent // 100
    errors = sum(r[2] for r in ranked)
    found = sum(r[2] for r in ranked[:k])
    return k, found, errors * k / n, (errors - found) / (n - k)


def main():
    with Path("reports/test_predictions.csv").open(encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    print("# Routing low-confidence news for editorial review\n")
    print(f"Replay of {len(rows):,} AG News test predictions. Each model sends its lowest "
          "scores to review first. Equal scores use ascending source row ID.\n")
    print("| Model | Reviewed | Errors routed | Expected at random | Error rate among automatic decisions |")
    print("|---|---:|---:|---:|---:|")
    for model in ("tfidf", "minilm"):
        for pct in (0, 5, 10, 20):
            k, found, random, rate = summarize(rows, model, pct)
            print(f"| {model} | {k} ({pct}%) | {found} | {random:.1f} | {rate:.2%} |")
    print("\nRandom expectation = review count × overall error rate. Routing an error "
          "does not guarantee an editor fixes it. These are batch rankings, not calibrated "
          "probabilities or production thresholds. Validate any chosen policy on new articles.\n")
    print("Reproduce from the repository root with `python review_queue.py`.")


if __name__ == "__main__":
    main()
