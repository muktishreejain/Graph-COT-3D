"""GraphExecutor variant using probabilistic relation traversal."""

from __future__ import annotations

from typing import List, Set

from graphspar3d.core.probabilistic_graph_io import query_relation_neighbors_probabilistic
from graphspar3d.core.scene_graph_io import node_label
from graphspar3d.symgrap.graph_executor import GraphExecutor, NodeSet


class ProbabilisticGraphExecutor(GraphExecutor):
    """Uses relation_probs on edges when traversing spatial relations."""

    def __init__(self, graph: dict, trace=None, *, prob_threshold: float = 0.25):
        super().__init__(graph, trace=trace)
        self.prob_threshold = prob_threshold

    def _traverse_from_anchor(
        self,
        anchor_ids: NodeSet,
        relation: str,
        *,
        prefer_single: bool = False,
    ):
        neighbors, edge_triples, mode = query_relation_neighbors_probabilistic(
            self.graph,
            anchor_ids,
            relation,
            prefer_single=prefer_single,
            prob_threshold=self.prob_threshold,
        )
        neighbors -= anchor_ids
        anchor_labels = [node_label(self.node_index[i]) for i in anchor_ids if i in self.node_index]
        neighbor_labels = [node_label(self.node_index[n]) for n in neighbors if n in self.node_index]
        return neighbors, edge_triples, mode
