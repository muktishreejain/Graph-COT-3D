# GPT-4o mini SOTA Evaluation Setup

## ⚠️ Security: Revoke Exposed PAT Immediately

If you already have a GitHub PAT exposed, you **MUST revoke it immediately**:

1. Go to https://github.com/settings/tokens?type=pat
2. Find and delete any exposed tokens
3. Create a new token

## Step 1: Create GitHub Personal Access Token

1. Go to https://github.com/settings/tokens?type=pat
2. Click **"Generate new token"** → **"Personal access token (classic)"**
3. Give it a name: `SOTA Evaluation`
4. Select scopes:
   - ☑ `repo` (full control of private repositories)
   - ☑ `read:org` (read organization data)
5. Click **"Generate token"**
6. **Copy the token immediately** (you won't see it again)

## Step 2: Set Environment Variable

**PowerShell:**
```powershell
$Env:GITHUB_TOKEN="ghp_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
```

**Bash/Linux:**
```bash
export GITHUB_TOKEN="ghp_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
```

**Windows Command Prompt:**
```cmd
set GITHUB_TOKEN=ghp_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
```

Verify it's set:
```powershell
echo $Env:GITHUB_TOKEN
```

## Step 3: Install Dependencies

```bash
pip install openai pillow
```

## Step 4: Run Evaluation

### Option A: Full Evaluation (First Run)

```bash
conda run -n final_full_pipeline python scripts/run_gpt4o_mini_evaluation.py \
  --output-base outputs/sota/gpt4o_mini \
  --image-dir data/CLEVR_CoGenT_v1.0/images/valB \
  --questions-file outputs/cogent_spatialocc_10k/spatialquestions.json \
  --max-images 500
```

This will:
- Evaluate all 500 images (~10,000 questions)
- Save predictions to `outputs/sota/gpt4o_mini/predictions.json`
- Generate category metrics in `outputs/sota/gpt4o_mini/category_accuracy.json`
- Create confusion matrix in `outputs/sota/gpt4o_mini/confusion_matrix.json`
- Generate paper comparison in `outputs/paper/sota_comparison.{md,json}`

### Option B: Resume From Checkpoint

If the evaluation was interrupted, it will automatically resume from the last checkpoint:

```bash
conda run -n final_full_pipeline python scripts/run_gpt4o_mini_evaluation.py \
  --output-base outputs/sota/gpt4o_mini
```

### Option C: Generate Paper Comparison From Existing Results

If you already have `outputs/sota/gpt4o_mini/summary.json`:

```bash
conda run -n final_full_pipeline python scripts/run_gpt4o_mini_evaluation.py \
  --skip-evaluation \
  --output-base outputs/sota/gpt4o_mini \
  --paper-output outputs/paper
```

## Output Files

```
outputs/sota/gpt4o_mini/
├── predictions.json           # All predictions with correctness
├── summary.json               # Overall accuracy metrics
├── category_accuracy.json     # Per-category breakdown
├── confusion_matrix.json      # Prediction confusion matrix
└── checkpoint.json            # (temporary, deleted after completion)

outputs/paper/
├── sota_comparison.md         # Comparison table (markdown)
└── sota_comparison.json       # Comparison data (JSON)
```

## Expected Results

The model will be evaluated on:
- **Spatial Single-Hop**: Simple spatial relationships ("Is X left of Y?")
- **Spatial Multi-Hop**: Chained relationships ("Is X left of Y which is above Z?")
- **Occlusion**: Hidden objects ("How many objects are fully visible?")
- **Counterfactual**: "What if" scenarios ("If X were removed, how many objects?")

Example output table (in `outputs/paper/sota_comparison.md`):

| Method              | Spatial Single-Hop | Spatial Multi-Hop | Occlusion | Counterfactual | Overall |
| ------------------- | -----------------: | ----------------: | --------: | -------------: | ------: |
| GPT-4o mini         |              45.3% |              32.1% |      28.5% |           15.2% |   35.4% |
| Graph-CoT-3D (Ours) |              92.1% |              88.5% |      86.3% |           83.7% |   89.9% |

## Troubleshooting

### `ModuleNotFoundError: No module named 'openai'`
```bash
pip install openai
```

### `ValueError: GITHUB_TOKEN environment variable not set`
Make sure you set the token in your current terminal session:
```powershell
$Env:GITHUB_TOKEN="your_token_here"
```

### API Rate Limits
GitHub Models has rate limits (typically 15 requests/min for free tier). The evaluation will:
- Handle timeouts gracefully
- Retry failed requests (3 attempts)
- Support resuming from checkpoints

### Image Not Found Errors
Verify the CoGenT image directory exists:
```bash
ls data/CLEVR_CoGenT_v1.0/images/valB/ | head -10
```

## Key Design Decisions

1. **No Hardcoded Credentials**: Token read from `$GITHUB_TOKEN` environment variable only
2. **Deterministic Decoding**: `temperature=0.0` for reproducible results
3. **Checkpoint Every 100 Questions**: Can resume if interrupted
4. **Image Compression**: Base64 JPEG encoding with 95% quality (trade-off between fidelity and API payload)
5. **Answer Normalization**: Uses existing `Answer` matcher from pipeline for consistency with Graph-CoT-3D baseline

## Next Steps

After evaluation completes:

1. Review `outputs/paper/sota_comparison.md` to see final comparison
2. Check category breakdown in `outputs/sota/gpt4o_mini/category_accuracy.json`
3. Analyze failure modes in confusion matrix
4. Compare with Graph-CoT-3D results to highlight advantages

## References

- [GitHub Models Documentation](https://github.com/marketplace/models)
- [OpenAI Python Client](https://github.com/openai/openai-python)
- [CLEVR-CoGenT Dataset](https://drive.google.com/uc?id=1E5YJKsKSy6DrDh-NzM3N1cCl0r0Z4-3F)
