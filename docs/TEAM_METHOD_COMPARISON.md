# Deciding teams: per-clip kit colour vs a small model (2026-11-24, first comparison)

Run: `python scripts/compare_team_methods.py output/team_methods/compare-v1.json` (`.venv`, `PYTHONPATH=src`). Settings were fixed before scoring; one run, nothing tuned afterwards.
Current method is not preset to kit colours: it builds a palette per clip, over-clusters tracks into 7 groups and merges to 2 teams. Match-specific parts: the yellow-shirt referee rule, and thresholds tuned on clip_544_574.

Share of reviewed, non-contact player observations given the right team (n = 1,488 / 1,782; 59 / 87 track-team groups). New methods include the +-4 observation vote.
| method | labels needed | clip_544_574 (tuning clip) | clip_1456_1486 | pooled |
|---|---|---|---|---|
| current kit colour | none | 99.0% | 93.4% | 95.9% |
| MobileNetV3-small, 2 clusters | none | 95.1% | 98.9% | 97.2% |
| ResNet18, 2 clusters | none | 96.6% | 96.9% | 96.8% |
| colour histogram + logistic | other clip | 94.4% | 97.2% | 95.9% |
| MobileNetV3-small + logistic | other clip | 99.9% | 99.0% | 99.4% |
| ResNet18 + logistic | other clip | 97.5% | 97.3% | 97.4% |
Without the vote each new method loses 0.4-2.1 points (script output). CPU cost per crop: MobileNetV3-small 4.9 ms, ResNet18 35 ms.
Two-tone segments the owner flagged on the second clip (n = 261, chosen because the current method failed there, so biased against it): current 77.0%, MobileNet clusters 97.7%, MobileNet trained 97.7%, ResNet clusters 89.3%, histogram trained 87.7%.

Limits
- Same match and same kits in both clips. "Trained on the other clip" says nothing about another match: a trained classifier needs new labels per kit pairing.
- Team vs team only. The new methods always pick a team; the current one can also reject staff/odd crops (`other`). Referee and touchline rejection are not compared. All methods rely on the pipeline's contact and role filters.
- Contact boxes and uncorrected mixed tracks are not scored. Truth came from reviewing the current method's output with one verdict per track, so unnoticed swaps are mislabelled.
- Observations within a track are correlated; two clips cannot separate differences of a few points.

Next test (decides it): a clip from a different match with different kits, reviewed without showing any method's verdict. Run the current method and MobileNet clusters unchanged; for the trained model, measure how many labelled tracks it needs.
