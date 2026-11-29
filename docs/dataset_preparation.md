# Dataset and benchmark preparation

## 1. CLEVR and CLEVR-CoGenT

GraphSpaR3D is evaluated on synthetic CLEVR renders (480 × 320 RGB PNG). Neither dataset is
redistributed here. Download both from the [official CLEVR page](https://cs.stanford.edu/people/jcjohns/clevr/)
and extract them into `data/`:

| Archive | Size (approx.) | Used for |
|---|---|---|
| `CLEVR_v1.0.zip` | 18 GB | CLEVR split of the benchmark (val), shape-head training crops (train/val) |
| `CLEVR_CoGenT_v1.0.zip` | 24 GB | CLEVR-CoGenT split of the benchmark (valB) |

Both datasets are released by their authors under CC BY 4.0. See the `LICENSE.txt` inside each archive.

Expected layout:

```
data/
├── CLEVR_v1.0/
│   ├── images/{train,val,test}/CLEVR_<split>_<index>.png
│   ├── questions/CLEVR_{train,val,test}_questions.json
│   └── scenes/CLEVR_{train,val}_scenes.json
└── CLEVR_CoGenT_v1.0/
    ├── images/{trainA,valA,valB,testA,testB}/
    ├── questions/
    └── scenes/CLEVR_{trainA,valA,valB}_scenes.json
```

The roots are set in `configs/clevr.yaml` and `configs/clevr_spatialocc_10k.yaml`
(`dataset.clevr_root`, `dataset.cogent_root`). Check the layout with:

```bash
python tools/setup/verify_clevr_data.py
```

Expected output (each line lists the PNG count, the images with questions, the missing images and
whether scenes are present):

```
clevr    val        15000   15000     0 yes    OK
cogent   valA       15000   15000     0 yes    OK
cogent   valB       15000   15000     0 yes    OK
```

The pipeline uses the RGB image only. Scene annotations are read solely to build the benchmark
questions, the ground-truth scene graphs, and the shape-head training crops. No preprocessing,
resizing or intensity normalisation of the images is needed beyond what each foundation model's own
processor applies.

## 2. Building CLEVR-SpatialOcc-10K

The benchmark is generated deterministically from the official scene annotations by
`graphspar3d.benchmark.spatialocc_10k` (with `question_generator.py` and `gt_scene_graph.py`):

```bash
python tools/benchmark/generate_spatial_questions.py --config configs/clevr_spatialocc_10k.yaml \
    --dataset clevr  --split val  --benchmark spatialocc_10k \
    --output outputs/clevr_spatialocc_10k/spatialquestions.json

python tools/benchmark/generate_spatial_questions.py --config configs/clevr_spatialocc_10k.yaml \
    --dataset cogent --split valB --benchmark spatialocc_10k \
    --output outputs/cogent_spatialocc_10k/spatialquestions.json
```

| Property | Value (from `configs/clevr_spatialocc_10k.yaml`) |
|---|---|
| Images | first 500 validation images per split, ordered by image index (CLEVR `val`, CoGenT `valB`) |
| Questions per image | 20 |
| Category budget per image | `spatial_single_hop` 5, `spatial_multi_hop` 5, `occlusion_presence` 3, `occlusion_count` 3, `counterfactual_visibility` 4 |
| Seed | 42 |
| Total | CLEVR 10,000 + CoGenT 9,974 = **19,974** questions |

CoGenT has 26 fewer questions because a few Val-B scenes cannot fill every category. The CoGenT
split has 2,490 single-hop, 2,490 multi-hop and 1,494 occlusion-presence questions instead of
2,500, 2,500 and 1,500.

Each question record holds:

| Field | Contents |
|---|---|
| `question`, `answer` | the question text and its answer |
| `category`, `subtype` | the question category and subtype |
| `program` | the CLEVR-style functional program, executed by SymGrap |
| `anchor_index`, `anchor_label` | the anchor object |
| `target_indices` | the indices of the target objects |
| `evidence_edges` | the scene-graph edges that support the answer |
| `image_filename`, `image_index`, `image_id`, `split` | which image the question belongs to |
| `qid` | the question id |

**Reproducibility check.** Regenerating both splits with the commands above produced question
sets identical to the ones used for the paper: the same `(image, question, answer, program)`
tuples for all 19,974 questions.

### Ground-truth relations

The ground truth is defined in `graphspar3d/benchmark/gt_scene_graph.py` and `convention.py`.

- **Spatial relations** follow CLEVR's own definitions. `left_of` and `right_of` compare the lateral
  coordinate, and `front_of` and `behind` compare depth.
- **Occlusion pairs** use the same geometric rule as the pipeline: an object occludes the object
  behind it whose 2D bounding-box centre is nearest. These labels are geometric, not pixel-level
  visibility measurements. As the paper notes, the occlusion answers are strongly skewed towards a
  single value.
- **Counterfactual visibility** questions ask what becomes visible when an object is removed, and
  they are answered with the same occlusion rule.

### Splits and leakage

There is no training split for the reasoning modules: scene-graph construction and reasoning are
deterministic. The only learned component is the shape head (see [training.md](training.md)). It is
trained on crops from CLEVR **train** scenes, and its best epoch is chosen on crops from **all**
CLEVR val scenes. That val set includes the 500 CLEVR benchmark images. CoGenT Val-B images are
never used in training or model selection.
