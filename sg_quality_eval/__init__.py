"""Scene graph quality evaluation suite for GraphSpaR-3D.

Evaluates predicted scene graphs against ground-truth CLEVR scene graphs:
graph edit distance, relation consistency, symbolic executability/fidelity,
and structural graph statistics. Does not train or run any model — it only
reads already-generated scene graph JSON files.
"""
