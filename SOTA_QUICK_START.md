# SOTA Evaluation Quick Start

## 1. Revoke Exposed PAT (if applicable)

If you already have the token in a previous message, revoke it immediately:
- Go to https://github.com/settings/tokens?type=pat
- Delete any exposed tokens
- Create a new one

## 2. Create New Token

https://github.com/settings/tokens?type=pat
- New token (classic)
- Scopes: `repo`, `read:org`
- Copy the token value

## 3. Set Token in Terminal

**PowerShell:**
```powershell
$Env:GITHUB_TOKEN="ghp_your_new_token_here"
```

## 4. Install Dependency
```bash
pip install openai pillow
```

## 5. Run Evaluation

```bash
conda run -n final_full_pipeline python scripts/run_gpt4o_mini_evaluation.py \
  --max-images 500 \
  --output-base outputs/sota/gpt4o_mini
```

**Progress:** Shows a progress bar. Saves checkpoints every 100 questions.

**Outputs:**
- `outputs/sota/gpt4o_mini/predictions.json` - All predictions
- `outputs/sota/gpt4o_mini/summary.json` - Overall metrics
- `outputs/paper/sota_comparison.md` - Paper table
- `outputs/paper/sota_comparison.json` - Comparison data

## 6. View Results

```bash
# Paper comparison table
cat outputs/paper/sota_comparison.md

# Category breakdown
cat outputs/sota/gpt4o_mini/category_accuracy.json
```

## Resume if Interrupted

```bash
conda run -n final_full_pipeline python scripts/run_gpt4o_mini_evaluation.py \
  --output-base outputs/sota/gpt4o_mini
```

Auto-detects and resumes from checkpoint.

---

**Full documentation:** See [docs/SOTA_EVALUATION_SETUP.md](../docs/SOTA_EVALUATION_SETUP.md)
