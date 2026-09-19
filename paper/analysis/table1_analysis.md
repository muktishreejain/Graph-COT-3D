# Table 1 — Statistical Analysis (Perception Ablation)

- Raw SAM2 Masks: Overall QA = 80.83% (baseline).
- + Background Filtering: Overall QA = 88.99% (+8.16 pp vs previous configuration).
- + Phantom Filtering: Overall QA = 89.01% (+0.02 pp vs previous configuration).
- + Graph-aware Deduplication: Overall QA = 89.01% (+0.00 pp vs previous configuration).
- + Attribute Fusion (DINOv2 + VGGT): Overall QA = N/A (no eval directory).
- Full Proposed Pipeline: Overall QA = 89.01% (+0.00 pp vs previous configuration).

From Raw SAM2 masks to the full proposed pipeline, Overall QA accuracy changes by +8.18 percentage points (relative change +10.12%), from 80.83% to 89.01%.
Object recall changes by -7.45 percentage points over the same range (98.52% to 91.07%).

The largest single-step Overall-QA improvement is contributed by **+ Background Filtering** (+8.16 pp). The smallest (or most negative) single-step change is **+ Graph-aware Deduplication** (+0.00 pp).
The duplicate-detection rate moves from 10.32% (Raw SAM2) to 11.62% (Full Pipeline).

All values above are computed directly from each configuration's node_recall_report.json, summary.json, and predicted scene graphs; no value is hardcoded. Configurations without a dedicated evaluation directory are reported as N/A and excluded from the incremental comparison.
