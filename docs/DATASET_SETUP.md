# Dataset Setup

## CLEVR v1.0

Download from the [CLEVR website](https://cs.stanford.edu/people/jcjohns/clevr/).

Expected layout:

```
data/CLEVR_v1.0/
  images/val/*.png
  questions/CLEVR_val_questions.json
  scenes/CLEVR_val_scenes.json
```

Update paths in `configs/clevr.yaml` if needed.

## CLEVR-CoGenT v1.0

```
data/CLEVR_CoGenT_v1.0/
  images/valB/*.png
  questions/CLEVR_valB_questions.json
  scenes/CLEVR_valB_scenes.json
```

## Verify

```powershell
python scripts/setup/verify_clevr_data.py
```
