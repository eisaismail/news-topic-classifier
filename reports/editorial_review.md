# Routing low-confidence news for editorial review

Replay of 7,600 AG News test predictions. Each model sends its lowest scores to review first. Equal scores use ascending source row ID.

| Model | Reviewed | Errors routed | Expected at random | Error rate among automatic decisions |
|---|---:|---:|---:|---:|
| tfidf | 0 (0%) | 0 | 0.0 | 10.28% |
| tfidf | 380 (5%) | 181 | 39.0 | 8.31% |
| tfidf | 760 (10%) | 319 | 78.1 | 6.75% |
| tfidf | 1520 (20%) | 502 | 156.2 | 4.59% |
| minilm | 0 (0%) | 0 | 0.0 | 10.97% |
| minilm | 380 (5%) | 178 | 41.7 | 9.09% |
| minilm | 760 (10%) | 319 | 83.4 | 7.53% |
| minilm | 1520 (20%) | 507 | 166.8 | 5.38% |

Random expectation = review count × overall error rate. Routing an error does not guarantee an editor fixes it. These are batch rankings, not calibrated probabilities or production thresholds. Validate any chosen policy on new articles.

## Topic breakdown at 10% review capacity

Each model has one queue across all topics. The breakdown uses dataset labels after ranking. Automatic decisions are predictions that bypass review.

| Model | Dataset topic | Reviewed | Errors routed / total errors | Errors missed / automatic decisions |
|---|---|---:|---:|---:|
| tfidf | World | 169 | 72 / 217 | 145 / 1731 |
| tfidf | Sports | 112 | 46 / 61 | 15 / 1788 |
| tfidf | Business | 232 | 104 / 274 | 170 / 1668 |
| tfidf | Science and Technology | 247 | 97 / 229 | 132 / 1653 |
| minilm | World | 174 | 72 / 220 | 148 / 1726 |
| minilm | Sports | 82 | 29 / 52 | 23 / 1818 |
| minilm | Business | 269 | 123 / 284 | 161 / 1631 |
| minilm | Science and Technology | 235 | 95 / 278 | 183 / 1665 |

Reproduce from the repository root with `python review_queue.py`.
