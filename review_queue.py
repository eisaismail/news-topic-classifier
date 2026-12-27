"""Run python review_queue.py from the repository root. No retraining required."""
import csv
from collections import Counter
from pathlib import Path

TOPICS = ("World", "Sports", "Business", "Science and Technology")


def rank_for_review(rows, model, percent):
    ranked = []
    for row in rows:
        score = float(row[model + "_score"])
        truth, pred = int(row["label"]), int(row[model + "_prediction"])
        if not 0 <= score <= 1 or min(pred, truth) < 0 or max(pred, truth) >= len(TOPICS):
            raise ValueError("Invalid prediction")
        ranked.append((score, int(row["row_id"]), truth, pred != truth))
    n = len(ranked)
    if not n or len({r[1] for r in ranked}) != n or not 0 <= percent < 100:
        raise ValueError("Require unique rows and a review budget below 100%")
    ranked.sort()
    return ranked, n * percent // 100


def summarize(rows, model, percent):
    """Allocate review capacity by low confidence, breaking ties by source ID."""
    ranked, k = rank_for_review(rows, model, percent)
    n = len(ranked)
    errors = sum(row[3] for row in ranked)
    found = sum(row[3] for row in ranked[:k])
    return k, found, errors * k / n, (errors - found) / (n - k)


def summarize_by_topic(rows, model, percent):
    """Return reviewed, routed errors, automatic decisions and missed errors by label."""
    ranked, k = rank_for_review(rows, model, percent)
    reviewed = Counter(label for _, _, label, _ in ranked[:k])
    routed_errors = Counter(label for _, _, label, wrong in ranked[:k] if wrong)
    automatic = Counter(label for _, _, label, _ in ranked[k:])
    missed_errors = Counter(label for _, _, label, wrong in ranked[k:] if wrong)
    return {
        topic: (reviewed[label], routed_errors[label], automatic[label], missed_errors[label])
        for label, topic in enumerate(TOPICS)
    }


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
    print("## Topic breakdown at 10% review capacity\n")
    print("Each model has one queue across all topics. The breakdown uses dataset labels "
          "after ranking. Automatic decisions are predictions that bypass review.\n")
    print("| Model | Dataset topic | Reviewed | Errors routed / total errors | "
          "Errors missed / automatic decisions |")
    print("|---|---|---:|---:|---:|")
    for model in ("tfidf", "minilm"):
        for topic, counts in summarize_by_topic(rows, model, 10).items():
            reviewed, routed, automatic, missed = counts
            print(f"| {model} | {topic} | {reviewed} | {routed} / {routed + missed} | "
                  f"{missed} / {automatic} |")
    print()
    print("Reproduce from the repository root with `python review_queue.py`.")


if __name__ == "__main__":
    main()
