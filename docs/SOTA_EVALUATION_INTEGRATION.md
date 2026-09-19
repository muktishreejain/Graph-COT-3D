# GPT-4o mini SOTA Evaluation - Integration Guide

## Overview

This document describes the SOTA evaluation framework for comparing **GPT-4o mini** (pure VLM baseline) with **Graph-CoT-3D** on CLEVR-CoGenT.

## Architecture

```
clevr/gpt4o_mini_evaluator.py
  └─ GPT4oMiniEvaluator class
     ├─ _init_client()           # Initialize OpenAI client (GitHub Models endpoint)
     ├─ query_model()            # Send image+question to GPT-4o mini
     ├─ evaluate()               # Main loop: iterate through questions
     ├─ _compute_summary()       # Compute metrics
     └─ save_results()           # Write outputs

scripts/run_gpt4o_mini_evaluation.py
  └─ CLI wrapper
     ├─ parse arguments
     ├─ call GPT4oMiniEvaluator
     ├─ load_graph_cot_baseline() # Read outputs/cogent_spatialocc_10k/full/summary.json
     └─ generate_paper_comparison() # Create tables for paper
```

## Key Features

### 1. Credential Management

- **No hardcoded tokens**: Token read from `$GITHUB_TOKEN` environment variable only
- **Clear error messages**: If token not set, error explains how to configure it
- **API Endpoint**: Uses `https://models.github.ai/inference` (GitHub's free tier)

```python
token = os.environ.get("GITHUB_TOKEN")
if not token:
    raise ValueError("GITHUB_TOKEN environment variable not set")

client = OpenAI(
    base_url="https://models.github.ai/inference",
    api_key=token,
)
```

### 2. Image Encoding

- Loads images from disk (CLEVR-CoGenT `valB` split)
- Converts to JPEG (95% quality) base64 encoding
- Sends to API as `data:image/jpeg;base64,...`

```python
def _load_image_base64(self, image_path: Path) -> str:
    with Image.open(image_path) as img:
        img = img.convert("RGB")
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=95)
        return base64.standard_b64encode(buffer.read()).decode("utf-8")
```

### 3. Question Answering

- Sends image + question to GPT-4o mini
- Uses `temperature=0.0` for deterministic outputs
- Normalizes answers using existing `Answer` matcher
- Compares normalized predictions vs normalized ground truth

```python
def query_model(self, image_base64: str, question: str) -> str:
    response = self.client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": f"Answer: {question}"},
                {"type": "image_url", "image_url": {
                    "url": f"data:image/jpeg;base64,{image_base64}"
                }},
            ],
        }],
        temperature=0.0,  # Deterministic
        max_tokens=50,
    )
    return response.choices[0].message.content.strip()
```

### 4. Checkpoint & Resume

- Saves intermediate results every 100 questions to `checkpoint.json`
- Automatically detects and resumes from checkpoint if interrupted
- Cleans up checkpoint after successful completion

```python
if len(self.predictions) % self.checkpoint_interval == 0:
    self._save_checkpoint()  # Save to checkpoint.json
    
# On next run:
checkpoint_path = self.output_dir / "checkpoint.json"
if checkpoint_path.exists():
    self.predictions = json.load(checkpoint_path)  # Resume
```

### 5. Metrics Computation

Computes:
- **Overall accuracy**: Correct predictions / total
- **Category accuracy**: Per-question-type breakdown (spatial_single_hop, spatial_multi_hop, occlusion, counterfactual)
- **Confusion matrix**: Predicted answer → ground truth answer distribution

```python
def _compute_summary(self) -> Dict[str, Any]:
    correct = sum(1 for p in self.predictions if p["is_correct"])
    overall_accuracy = correct / len(self.predictions)
    
    category_accuracy = {}
    for category, results in self.results_by_category.items():
        category_accuracy[category] = {
            "accuracy": sum(results) / len(results),
            "count": len(results),
        }
    
    return {
        "overall_accuracy": overall_accuracy,
        "category_accuracy": category_accuracy,
        "confusion_matrix": self._build_confusion_matrix(),
    }
```

### 6. Paper Comparison

Automatically generates:

**outputs/paper/sota_comparison.md:**
```markdown
| Method              | Spatial Single-Hop | Spatial Multi-Hop | Occlusion | Counterfactual | Overall |
| ------------------- | -----------------: | ----------------: | --------: | -------------: | ------: |
| GPT-4o mini         |              45.3% |              32.1% |      28.5% |           15.2% |   35.4% |
| Graph-CoT-3D (Ours) |              92.1% |              88.5% |      86.3% |           83.7% |   89.9% |
```

**outputs/paper/sota_comparison.json:**
```json
{
  "models": ["GPT-4o mini", "Graph-CoT-3D (Ours)"],
  "spatial_single_hop": [0.453, 0.921],
  "spatial_multi_hop": [0.321, 0.885],
  ...
}
```

## Programmatic Usage

### Basic Evaluation

```python
from clevr.gpt4o_mini_evaluator import GPT4oMiniEvaluator

evaluator = GPT4oMiniEvaluator(
    output_dir="outputs/sota/gpt4o_mini",
    image_dir="data/CLEVR_CoGenT_v1.0/images/valB",
    questions_file="outputs/cogent_spatialocc_10k/spatialquestions.json",
    max_images=500,
)

summary = evaluator.evaluate()
evaluator.save_results()

print(f"Overall accuracy: {summary['overall_accuracy']:.4f}")
```

### With Custom Configuration

```python
evaluator = GPT4oMiniEvaluator(
    output_dir="outputs/sota/custom_run",
    image_dir="data/CLEVR_CoGenT_v1.0/images/valB",
    questions_file="outputs/cogent_spatialocc_10k/spatialquestions.json",
    max_images=100,  # Quick test run
    batch_size=1,
    checkpoint_interval=50,  # More frequent checkpoints
)

summary = evaluator.evaluate()
```

### Generate Comparison After Evaluation

```python
from scripts.run_gpt4o_mini_evaluation import (
    load_graph_cot_baseline,
    generate_paper_comparison,
)
import json

# Load both results
with open("outputs/sota/gpt4o_mini/summary.json") as f:
    gpt4o_results = json.load(f)

baseline = load_graph_cot_baseline()

# Generate comparison artifacts
generate_paper_comparison(gpt4o_results, baseline)
```

## Command-Line Usage

### Full Evaluation (First Run)

```bash
python scripts/run_gpt4o_mini_evaluation.py \
  --output-base outputs/sota/gpt4o_mini \
  --image-dir data/CLEVR_CoGenT_v1.0/images/valB \
  --questions-file outputs/cogent_spatialocc_10k/spatialquestions.json \
  --max-images 500
```

### Resume From Checkpoint

```bash
python scripts/run_gpt4o_mini_evaluation.py \
  --output-base outputs/sota/gpt4o_mini
```

### Quick Test (10 images)

```bash
python scripts/run_gpt4o_mini_evaluation.py \
  --max-images 10 \
  --output-base outputs/sota/gpt4o_mini_test
```

### Generate Comparison Only (Skip Evaluation)

```bash
python scripts/run_gpt4o_mini_evaluation.py \
  --skip-evaluation \
  --output-base outputs/sota/gpt4o_mini \
  --paper-output outputs/paper
```

## Output Structure

```
outputs/sota/gpt4o_mini/
├── predictions.json          # All 5000 predictions
│   └─ [
│       {
│         "image": "image_000000.png",
│         "image_idx": 0,
│         "question_idx": 0,
│         "question": "Is any object to the right of the large red metal cube?",
│         "predicted_answer": "yes",
│         "predicted_answer_norm": "yes",
│         "ground_truth": "Yes",
│         "ground_truth_norm": "yes",
│         "is_correct": true,
│         "question_type": "spatial_single_hop",
│         "program": [...]
│       },
│       ...
│     ]
│
├── summary.json              # Aggregated metrics
│   └─ {
│       "model": "gpt-4o-mini",
│       "dataset": "cogent",
│       "split": "valB",
│       "total_questions": 10000,
│       "correct_predictions": 3540,
│       "overall_accuracy": 0.354,
│       "category_accuracy": {
│         "spatial_single_hop": {"accuracy": 0.453, "count": 2500},
│         "spatial_multi_hop": {"accuracy": 0.321, "count": 2500},
│         ...
│       },
│       "confusion_matrix": {...}
│     }
│
├── category_accuracy.json    # Just category breakdowns
├── confusion_matrix.json     # Just confusion matrix
└── checkpoint.json           # (temp, deleted after success)

outputs/paper/
├── sota_comparison.md        # Human-readable table
└── sota_comparison.json      # Machine-readable data
```

## Performance Characteristics

- **API Calls**: ~10,000 (one per question for 500 images × 20 questions avg)
- **Time per call**: ~2-5 seconds (including image encoding, API latency)
- **Total runtime**: ~6-10 hours for full 500-image run
- **Network**: ~200-300 MB (image uploads as base64)
- **Storage**: ~150 MB (all outputs + predictions)

## Baseline Comparison

The script automatically loads Graph-CoT-3D baseline from:
```
outputs/cogent_spatialocc_10k/full/summary.json
```

This file is generated by the standard evaluation pipeline and contains:
- Overall accuracy
- Per-category accuracies (spatial_single_hop, spatial_multi_hop, occlusion, counterfactual)

## Error Handling

The evaluator handles:
- **Missing images**: Logs warning, skips image
- **API failures**: Logs error, records "ERROR" answer, continues
- **Malformed questions**: Skips question, continues
- **Token not set**: Clear error message with setup instructions
- **Missing GITHUB_TOKEN**: Explicit ValueError with solution

## Next Steps

1. **Setup**: Follow [SOTA_QUICK_START.md](../SOTA_QUICK_START.md)
2. **Run**: Execute evaluation command
3. **Monitor**: Watch progress bar, check intermediate checkpoints
4. **Analyze**: Review `outputs/paper/sota_comparison.md`
5. **Iterate**: Adjust prompts, image quality, or model parameters as needed

## References

- [GitHub Models API Docs](https://github.com/marketplace/models)
- [OpenAI Python Library](https://github.com/openai/openai-python)
- [CLEVR-CoGenT Dataset](https://drive.google.com/uc?id=1E5YJKsKSy6DrDh-NzM3N1cCl0r0Z4-3F)
