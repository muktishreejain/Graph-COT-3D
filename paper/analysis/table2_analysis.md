# Table 2 — Statistical Analysis (End-to-End Performance)

## CLEVR-Val
- GT graph ceiling = 100.00%, predicted graph accuracy = 80.67%. The perception gap (ceiling - predicted) is 19.33 pp, indicating the headroom attributable to imperfect perception/graph construction rather than the reasoning executor.
- Among evaluated attributes, size accuracy is lowest (78.36%) and color is highest (98.92%); material is not evaluated (N/A).
- Strongest reasoning category: Occlusion (94.13%); weakest: Spatial Single-Hop (71.08%).
- Edge precision 98.87% vs edge recall 93.86% (recall-limited graph construction).

## CLEVR-CoGenT
- GT graph ceiling = 100.00%, predicted graph accuracy = 89.89%. The perception gap (ceiling - predicted) is 10.11 pp, indicating the headroom attributable to imperfect perception/graph construction rather than the reasoning executor.
- Among evaluated attributes, size accuracy is lowest (76.73%) and color is highest (98.93%); material is not evaluated (N/A).
- Strongest reasoning category: Occlusion (95.09%); weakest: Spatial Single-Hop (85.58%).
- Edge precision 98.89% vs edge recall 95.12% (recall-limited graph construction).

## Cross-dataset comparison
- Overall QA accuracy: CLEVR-Val = 80.68%, CLEVR-CoGenT = 89.89% (difference -9.21 pp).
- Predicted graph accuracy: CLEVR-Val = 80.67%, CLEVR-CoGenT = 89.89% (difference -9.22 pp).
- Object recall: CLEVR-Val = 98.53%, CLEVR-CoGenT = 98.32% (difference +0.21 pp).
- Perception gap: CLEVR-Val = 19.33%, CLEVR-CoGenT = 10.11% (difference +9.22 pp).

All reported numbers are loaded directly from evaluation outputs (summary.json, node_recall_report.json, spatial_ceiling.json, attribute_eval.json) or recomputed from saved predicted scene graphs against CLEVR ground-truth scenes. Both datasets use the identical evaluation protocol (same question generator, gold spatial programs, matching thresholds, and grading). Unavailable metrics are reported as N/A and never estimated.
