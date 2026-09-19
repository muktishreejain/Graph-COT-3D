"""Scene Graph Consistency Score (novel metric).

Detects logically contradictory spatial relations within a *single* predicted
scene graph (ground truth is not needed for this metric):

  1. Reciprocal same-relation contradictions:
       A left_of B  AND  B left_of A        (an asymmetric relation can't hold both ways)
  2. Opposite-relation contradictions on the same directed pair:
       A left_of B  AND  A right_of B       (A cannot be both left of and right of B)
  3. Duplicate edges:
       the exact same (source, target, relation) triple appears more than once

Consistency Score = 1 - (contradictory relations / total relations)
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

# Relation -> its logical opposite. Only asymmetric relations are checked;
# symmetric relations (e.g. "near", "overlap") never contradict themselves.
OPPOSITE_RELATIONS: Dict[str, str] = {
    "left_of": "right_of",
    "right_of": "left_of",
    "front_of": "behind",
    "behind": "front_of",
    "occludes": "occluded_by",
    "occluded_by": "occludes",
}


@dataclass
class ConsistencyResult:
    image_id: str
    total_relations: int
    contradictions: int
    reciprocal_contradictions: int
    opposite_contradictions: int
    duplicate_edges: int
    consistency_score: float
    contradiction_details: List[str] = field(default_factory=list)


def _edge_triples(graph: dict) -> List[Tuple[str, str, str]]:
    return [
        (str(e.get("source")), str(e.get("target")), str(e.get("relation")))
        for e in graph.get("edges", [])
    ]


def compute_consistency(image_id: str, pred_graph: dict) -> ConsistencyResult:
    """Compute the consistency score for one predicted scene graph."""
    triples = _edge_triples(pred_graph)
    total = len(triples)
    if total == 0:
        return ConsistencyResult(image_id, 0, 0, 0, 0, 0, 1.0)

    triple_counts = Counter(triples)
    # relation set present between each *unordered* pair, per direction
    pair_relations: Dict[Tuple[str, str], set] = {}
    for src, tgt, rel in triples:
        pair_relations.setdefault((src, tgt), set()).add(rel)

    bad_edges: set = set()
    details: List[str] = []
    reciprocal = 0
    opposite = 0
    duplicate = 0

    seen_pairs_for_reciprocal = set()
    for (src, tgt), rels in pair_relations.items():
        # 1. reciprocal same-relation: A rel B and B rel A for asymmetric rel
        if (tgt, src) in pair_relations and (src, tgt) not in seen_pairs_for_reciprocal:
            rev_rels = pair_relations[(tgt, src)]
            shared_asymmetric = {
                r for r in rels if r in OPPOSITE_RELATIONS and r in rev_rels
            }
            for r in shared_asymmetric:
                reciprocal += 1
                bad_edges.add((src, tgt, r))
                bad_edges.add((tgt, src, r))
                details.append(f"{src} {r} {tgt} AND {tgt} {r} {src} (reciprocal)")
            seen_pairs_for_reciprocal.add((src, tgt))
            seen_pairs_for_reciprocal.add((tgt, src))

        # 2. opposite-relation on the same directed pair: A left_of B & A right_of B
        for r in list(rels):
            opp = OPPOSITE_RELATIONS.get(r)
            if opp and opp in rels:
                opposite += 1
                bad_edges.add((src, tgt, r))
                bad_edges.add((src, tgt, opp))
                details.append(f"{src} {r} {tgt} AND {src} {opp} {tgt} (opposite)")

    # 3. exact duplicate triples
    for triple, count in triple_counts.items():
        if count > 1:
            extra = count - 1
            duplicate += extra
            bad_edges.add(triple)
            details.append(f"{triple[0]} {triple[2]} {triple[1]} duplicated x{count}")

    # each contradictory *event* counted once above; contradictory edges are
    # the distinct (src,tgt,rel) triples implicated, capped at total edges.
    contradictions = min(len(bad_edges), total)
    consistency_score = 1.0 - (contradictions / total)

    return ConsistencyResult(
        image_id=image_id,
        total_relations=total,
        contradictions=contradictions,
        reciprocal_contradictions=reciprocal,
        opposite_contradictions=opposite,
        duplicate_edges=duplicate,
        consistency_score=consistency_score,
        contradiction_details=details,
    )


def compute_consistency_for_pairs(pairs, pred_graphs: Dict[str, dict]) -> List[ConsistencyResult]:
    """Compute consistency for every predicted graph, keyed by image_id."""
    return [compute_consistency(p.image_id, pred_graphs[p.image_id]) for p in pairs]
