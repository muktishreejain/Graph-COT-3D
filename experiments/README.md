# experiments/

These are development scripts. They are kept for transparency: they record how thresholds and
filters were analysed and tuned. **None of them is needed to reproduce the paper.**

| Folder | Contents |
|---|---|
| `analysis/` | diagnostics, failure analyses, and threshold-tuning sweeps (`tune_*`, `analyze_*`, `diagnose_*`, `gold_*`, `*_gate*`) |
| `gates/` | stage-by-stage smoke scripts used during development; they need model weights and an image |
| `legacy/` | scripts written for earlier pipeline versions; they are kept as a record but no longer run against the current code |

These scripts may assume outputs from earlier development runs under `outputs/`.
