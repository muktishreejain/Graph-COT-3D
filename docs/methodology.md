# Methodology and code map

This page follows Section 3 of the paper. For each step it names the module that implements it and
the configuration key that controls it. Paths are relative to `graphspar3d/`. Configuration keys
name sections of the merged pipeline configuration (`configs/pipeline.yaml` and the other files
listed in [configs/README.md](../configs/README.md)), which is what the paper's runs used.

<p align="center"><img src="assets/fig1_framework_overview.png" width="95%" alt="GraphSpaR3D framework overview"></p>

The orchestration code is `pipeline/end_to_end.py`, which runs stages 01–05 and then calls
`pipeline/phases2_5.py` for reasoning, counterfactual validation, Graph-CoT and Qwen. It writes
one output folder per stage (`01_masks/` … `09_qwen/`). For benchmark images, `benchmark/image_runner.py`
runs the same pipeline and then executes every question of that image.

## 1. MuseP: multi-stage scene perception

| Step | Paper | Code | Config |
|---|---|---|---|
| Instance masks | SAM 2.1 automatic mask generation | `musep/models/sam2_amg.py` (`Sam2AmgDiscovery`), `psg3d/uncertainty/pipeline/stage01_masks.py` | `stage01_masks`, `small_object`, `under_detection_recovery`, `depth_split` |
| Background filtering | removes large floor/background fragments | `musep/perception/background_filter.py` (`reject_background_fragments`) | `background_filter` |
| Phantom filtering | removes small, low-evidence artefact masks | `musep/perception/phantom_filter.py` (`reject_harmful_phantoms`) | `phantom_filter` |
| Graph-aware de-duplication | merges duplicate detections of one object | `musep/perception/dedup.py` (`graph_aware_deduplicate_objects`) | `dedup` |
| Shape | frozen DINOv2 ViT-B/14 + linear head. A geometry override applies when the top-two margin is < 0.5 and geometry reliability is ≥ 0.85 | `musep/models/shape_classifier.py`, `musep/perception/fusion.py` (`decide_shape`), `musep/perception/geometry_shape.py` | `configs/shape_geometry_thresholds.json` (`strong_classifier_margin`, `min_geom_reliability_override`) |
| Colour | HSV voting | `psg3d/graph/scene_graph_builder.py` (`classify_color_with_confidence`). `musep/models/color_classifier.py` falls back to it when no colour checkpoint exists, which was the case for every reported result | `attributes` |
| Size | VGGT 3D lateral extent with a scene-adaptive threshold | `musep/perception/size_estimator.py`, `psg3d/graph/scene_graph_builder.py` (`_infer_lateral_size`) | `size_estimation` (`method: metric_3d_lateral`, `size_boundary`) |
| 3D geometry | VGGT-1B dense point map; masks projected to per-object point clouds | `musep/models/vggt_adapter.py`, `psg3d/uncertainty/pipeline/stage03_vggt.py`, `stage04_mask_projection.py` | `stage03_vggt`, `stage04_mask_projection` |

## 2. 3DPSG: 3D probabilistic scene graph

**Object lifting (Eq. 1–2).** Points whose depth lies outside the 5th–95th percentile are
removed (`utils/geometry_filter.py: filter_depth_outliers`, `low_pct=5`, `high_pct=95`).
`compute_geometry_stats` then returns the centroid **c**ᵢ, the extent **e**ᵢ and the geometry
reliability Rᵢ = clip(1 − std(z)/0.15, 0, 1).

**Node existence confidence.** `utils/geometry_filter.py: existence_confidence` computes

Eᵢ = 0.4·min(1, |𝒫ᵢ|/2000) + 0.3·min(1, |mᵢ|/3000) + 0.3·σᵢ^SAM

**Spatial edges.** `psg3d/graph/scene_graph_builder.py: _dense_directional_edges_for_ordered_pair`
assigns two edges to every ordered pair (i, j), using the signs of the 3D centroid differences:

- one lateral edge: `left_of` if xᵢ < xⱼ, otherwise `right_of`;
- one depth edge: `front_of` if zᵢ < zⱼ, otherwise `behind`.

The edge confidence is

wᵢⱼ = clip(0.55·min(Rᵢ, Rⱼ) + 0.45·min(Eᵢ, Eⱼ), 0.05, 1)·ωᵢⱼ

It is computed in `_node_pair_confidence`, with ωᵢⱼ = 0.35 (`unreliable_mask_edge_weight`) when
either mask is flagged as unreliable.

**Relation distribution (Eq. 4), optional.** `psg3d/graph/relation_probs.py` computes
hand-crafted geometric scores sᵣ and normalises them with a softmax. The scores are:

- logistic scores for the directional relations, with temperature 0.05;
- exp(−d/0.35) for proximity;
- a mask-overlap score for occlusion;
- a residual `none` score.

Following the paper, **this mode was not enabled for the reported results**. It is used only by
`tools/eval/evaluate_clevr_questions.py --probabilistic` (together with `symgrap/probabilistic_executor.py`).

**Occlusion.** `utils/occlusion_edges.py: add_nearest_behind_occlusion_edges` makes object *i*
occlude the object behind it whose 2D bounding-box centre is nearest, and adds
`occludes`/`occluded_by` edges. It runs when the config sets `occlusion.mode: nearest_behind`. The
benchmark ground truth uses the same rule (`benchmark/gt_scene_graph.py`). A second, mask-overlap
mode (`mask_overlap`) exists in `psg3d/uncertainty/pipeline/stage05_scene_graph.py`, but it was not
used for the reported results.

**Visibility and uncertainty.** `musep/perception/visibility.py` (mask overlap × depth margin) and
`psg3d/uncertainty/` attach per-node visibility and confidence fields to the graph. The QA results
depend only on the nodes, attributes and edges described above.

**Node identity.** `psg3d/graph/node_identity.py: apply_node_harmonization` renumbers nodes by
position and harmonises labels before the graph is saved (`node_identity` config). The paper's full
pipeline (89.34% on CLEVR) includes this step; the component ablation replay does not.

The graph is saved as `05_scene_graph/scene_graph.json`. Its schema is in
`docs/schemas/scene_graph.schema.json`.

## 3. SymGrap: symbolic graph reasoning

| Step | Code |
|---|---|
| Execute the benchmark's functional program (**oracle-program setting, used for all reported results**) | `symgrap/clevr_gold_program.py` (`execute_clevr_gold_program_traced`), called from `benchmark/image_runner.py` as `reasoner.reason(question, gold_program=qrec["program"])` |
| Rule-based natural-language parser (evaluated separately: 35.4% CLEVR / 35.5% CoGenT) | `symgrap/query_parser.py` (`parse_question`), `symgrap/clevr_compiler.py` |
| Graph executor and reasoner | `symgrap/graph_executor.py`, `symgrap/graph_reasoner.py` (`GraphReasoner`) |
| Ordered execution trace 𝒯 = {τ₁, …, τ_M} | `symgrap/reasoning_trace.py` (`ReasoningTrace`, `ReasoningStep`) |

## 4. Dual explainability and reasoning

| Step | Code |
|---|---|
| Counterfactual validation: C(x) = 𝟙(ŷ⁻ˣ ≠ ŷ), removing each node or edge used by the trace and re-executing the program | `explain/counterfactual/causal_validation.py` (`CausalValidator`), `node_removal.py`, `edge_removal.py` |
| Counterfactual *questions* (what becomes visible if X is removed / moved) | `explain/counterfactual/scene_mutation.py`, `visibility_prediction.py` |
| Evidence subgraph | `explain/xai/subgraph_extractor.py`, `evidence_graph.py`, `fidelity_metrics.py` |
| Graph Chain-of-Thought from the trace | `symgrap/graph_cot.py` (`build_graph_cot`), `benchmark/graph_cot_explainability.py` |
| Qwen2.5-VL-3B rephrasing. It never changes the answer | `explain/llm/qwen_adapter.py`, `explain/llm/prompt_builder.py`, `benchmark/graph_cot_qwen_verify.py`, prompt `explain/prompts/graph_cot_verify.txt` |

The paper notes that counterfactual validation is demonstrated on individual scenes, and that a
benchmark-scale evaluation of necessity and sufficiency is left to future work.

## Things the code computes that the reported results do not use

These are kept for transparency:

- IoU and orientation features in `_compute_edge_features` are stored on edges but do not enter
  the relation scores sᵣ.
- The material attribute is estimated heuristically (`classify_material`), but no benchmark
  question depends on it.
- The answer confidence reported with each answer is a fixed value set in
  `symgrap/answer_generator.py`: 0.85, or 0.35 when the referent is ambiguous. It is not a
  calibrated probability.
