# examples/

`images/clevr_sample_*.png` are six CLEVR renders (480 × 320) used for quick tests. CLEVR is
released under CC BY 4.0 by Johnson et al., CVPR 2017.

```bash
python tools/run_pipeline.py --image examples/images/clevr_sample_1.png --no_qwen \
    --question "How many objects are to the left of the brown cylinder?"
```
