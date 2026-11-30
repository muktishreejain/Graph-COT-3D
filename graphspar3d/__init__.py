"""GraphSpaR3D: neuro-symbolic 3D scene-graph spatial reasoning for explainable VQA.

Sub-packages follow the four modules of the paper:

* :mod:`graphspar3d.musep`     – MuseP, multi-stage scene perception (SAM 2.1, DINOv2, VGGT adapters
  and perception refinement).
* :mod:`graphspar3d.psg3d`     – 3DPSG, 3D probabilistic scene-graph construction (graph builder,
  relation probabilities, node/edge uncertainty, stage 01-05 pipeline).
* :mod:`graphspar3d.symgrap`   – SymGrap, symbolic graph reasoning (program execution, query parser,
  reasoning traces, Graph-CoT).
* :mod:`graphspar3d.explain`   – dual explainability (counterfactual validation, evidence subgraphs,
  Qwen2.5-VL explanation layer).

Supporting packages: :mod:`graphspar3d.benchmark` (CLEVR-SpatialOcc-10K construction and grading),
:mod:`graphspar3d.sg_quality_eval` (graph edit distance / fidelity), :mod:`graphspar3d.pipeline`
(end-to-end runner), :mod:`graphspar3d.pipeline_io`, :mod:`graphspar3d.core`, :mod:`graphspar3d.utils`,
:mod:`graphspar3d.visualization`.
"""

__version__ = "1.0.0"
