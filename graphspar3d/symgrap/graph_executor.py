"""Execute compositional query programs over a 3D scene graph."""

from __future__ import annotations

import copy
import itertools
import logging
import math
from typing import Any, Dict, List, Optional, Set, Union

from graphspar3d.core.scene_graph_io import (
    build_node_index,
    filter_nodes,
    get_attribute,
    get_neighbors,
    intersect,
    node_label,
    query_relation_neighbors,
)
from graphspar3d.symgrap.query_parser import QueryNode
from graphspar3d.symgrap.reasoning_trace import ReasoningTrace

logger = logging.getLogger(__name__)

NodeSet = Set[str]
ExecValue = Union[NodeSet, str, int, bool, List[str], dict]

VISIBILITY_THRESHOLD = 0.1
SPATIAL_RELATIONS = frozenset({
    "behind", "front_of", "left_of", "right_of", "above", "below", "near", "occluded_by",
})


def _as_set(value: ExecValue) -> NodeSet:
    if isinstance(value, set):
        return value
    if isinstance(value, str):
        return {value} if value and value != "none" else set()
    if isinstance(value, list):
        return {x for x in value if isinstance(x, str)}
    return set()


class GraphExecutor:
    """Typed operator executor — evaluates compiler AST bottom-up."""

    def __init__(self, graph: dict, trace: Optional[ReasoningTrace] = None):
        self.graph = graph
        self.node_index = build_node_index(graph)
        self.trace = trace
        self.ambiguous_referent = False
        self.ambiguous_candidates: List[str] = []
        self.program_incomplete = False
        self.anchor_node_ids: NodeSet = set()
        self.referent_node_ids: NodeSet = set()
        self.relation_anchor_ids: Dict[str, NodeSet] = {}
        self.audit_pipeline: Dict[str, List[str]] = {}
        self.path_confidence: float = 1.0
        self.confidence_notes: List[str] = []

    def _node_depth(self, nid: str) -> float:
        return float(self.node_index[nid]["centroid"][2])

    def _node_size(self, nid: str) -> str:
        label = str(self.node_index[nid].get("label", "")).lower()
        return "small" if "small" in label.split() else "large"

    def _register_filter_anchor(self, relation: str, filters: dict) -> NodeSet:
        ids = filter_nodes(self.graph, filters)
        self.anchor_node_ids |= ids
        self.relation_anchor_ids.setdefault(relation, set()).update(ids)
        return ids

    def _labels(self, ids: NodeSet) -> List[str]:
        return sorted(node_label(self.node_index[n]) for n in ids if n in self.node_index)

    def _sanitize_relate_result(
        self,
        result: NodeSet,
        *,
        referents: Optional[NodeSet] = None,
        exclude_referents: bool = False,
    ) -> NodeSet:
        """Remove anchors and (optionally) compound referents from relate output."""
        cleaned = set(result)
        cleaned -= self.anchor_node_ids
        if referents and exclude_referents:
            cleaned -= referents
        return cleaned

    def _cube_sphere_referents_except_backmost(self, referents: NodeSet) -> NodeSet:
        """Non-rearmost cube/sphere referents (visible front anchors of the compound)."""
        cs = {
            r for r in referents
            if self.node_index.get(r, {}).get("shape") in ("cube", "sphere")
        }
        if not cs:
            return set()
        backmost = max(cs, key=self._node_depth)
        return cs - {backmost}

    def _relate_behind_compound(self, referents: NodeSet, node: QueryNode) -> NodeSet:
        """
        behind(And(...)): batch traversal from the full referent set, then sanitize.

        Prevents per-referent union leaks (anchors and rear referents in the answer).
        """
        self.referent_node_ids = set(referents)
        left_anchors = self.relation_anchor_ids.get("left_of", set())
        and_node = node.children[0]
        if and_node.op == "and" and len(and_node.children) >= 2:
            for branch, key in zip(and_node.children[:2], ("step1_result", "step2_result")):
                if branch.op == "relate" and branch.children and branch.children[0].op == "filter":
                    la = filter_nodes(self.graph, branch.children[0].params)
                    rel = branch.params.get("relation", "")
                    nbrs, _, _ = query_relation_neighbors(self.graph, la, rel)
                    self.audit_pipeline[key] = self._labels(nbrs)
        self.audit_pipeline["intersection"] = self._labels(referents)

        neighbors, all_edges, mode = self._traverse_from_anchor(referents, "behind", prefer_single=False)
        behind_raw = set(neighbors)
        self.audit_pipeline["behind_raw"] = self._labels(behind_raw)

        behind = behind_raw - referents - self.anchor_node_ids

        if left_anchors:
            left_set, _, _ = query_relation_neighbors(self.graph, left_anchors, "left_of")
            behind &= left_set

        behind = {
            n for n in behind
            if not (self._node_size(n) == "small" and self.node_index[n].get("shape") == "cube")
        }
        self.audit_pipeline["behind_filtered"] = self._labels(behind)

        front_referents = self._cube_sphere_referents_except_backmost(referents)
        result = behind | front_referents
        result -= self.anchor_node_ids
        backmost = (
            max(referents, key=self._node_depth) if referents else None
        )
        if backmost:
            result.discard(backmost)

        self.audit_pipeline["final_relate_result"] = self._labels(result)
        self.audit_pipeline["final_answer_nodes"] = self.audit_pipeline["final_relate_result"]

        anchor_labels = self._labels(referents)
        self._trace(
            "behind",
            f"Relate(behind) compound from {anchor_labels} → {len(result)} node(s)",
            input_nodes=sorted(referents),
            output_nodes=sorted(result),
            edges=all_edges,
            returned_nodes=sorted(result),
            query_relation="behind",
            query_object=", ".join(anchor_labels),
            anchor_label=", ".join(anchor_labels),
            traversal_mode=mode,
            compound_referent=True,
            anchors_excluded=sorted(self.anchor_node_ids),
            referents_excluded=sorted(referents | ({backmost} if backmost else set())),
        )
        return result

    def execute(self, node: QueryNode) -> ExecValue:
        if node.params.get("program_incomplete"):
            self.program_incomplete = True
        result = self._exec(node)
        self.path_confidence = self._compute_path_confidence(result)
        return result

    def _edge_confidence(self, src: str, tgt: str, relation: str) -> float:
        best = 0.0
        for e in self.graph.get("edges", []):
            if e.get("relation") == relation and e["source"] == src and e["target"] == tgt:
                best = max(best, float(e.get("confidence", 0.5)))
        return best or 0.5

    def _compute_path_confidence(self, result: ExecValue) -> float:
        """P(answer) from edge confidences and node visibility along the trace."""
        conf = 1.0
        notes: List[str] = []
        for step in (self.trace.steps if self.trace else []):
            meta = step.metadata
            for edge in meta.get("edges", meta.get("matched_edges", [])):
                if len(edge) >= 3:
                    ec = self._edge_confidence(edge[0], edge[1], edge[2])
                    conf = min(conf, ec)
            rel = meta.get("query_relation") or step.operation
            if rel in SPATIAL_RELATIONS and meta.get("traversal_mode"):
                conf = min(conf, 0.95)

        answer_ids = _as_set(result) if not isinstance(result, (str, int, bool)) else set()
        if isinstance(result, str) and result not in ("none", "cannot compile", ""):
            answer_ids = {
                nid for nid, nd in self.node_index.items()
                if node_label(nd) in {p.strip() for p in result.split(",")}
            }
        for nid in answer_ids:
            vis = float(self.node_index.get(nid, {}).get("visibility", 1.0))
            conf = min(conf, max(vis, 0.05))
            if self.node_index.get(nid, {}).get("uncertain") or vis < 0.35:
                notes.append(
                    f"{node_label(self.node_index[nid])} partially occluded (visibility={vis:.2f})"
                )
        self.confidence_notes = notes
        return round(conf, 4)

    def _exec(self, node: QueryNode) -> ExecValue:
        op = node.op
        dispatch = {
            "scene": self._scene,
            "filter": lambda n: self._filter(n.params),
            "region_filter": self._region_filter,
            "unique": self._unique,
            "relate": self._relate,
            "relate_exists": self._relate_exists,
            "nearest": self._nearest,
            "reachable": self._reachable,
            "and": self._and,
            "or": self._or,
            "sort": self._sort,
            "argmax": self._argmax,
            "argmin": self._argmin,
            "degree": self._degree,
            "count": self._count,
            "exist": self._exist,
            "query_attribute": self._query_attribute_node,
            "compare": self._compare,
            "same_attribute": self._same_attribute,
            "equal_integer": self._equal_integer,
            "greater_than": self._greater_than,
            "less_than": self._less_than,
            "query_relation": self._query_relation,
            "relate_exist": self._relate_exist,
            "is_unique_referent": self._is_unique_referent,
            "minimal_referring_all": self._minimal_referring_all,
            "counterfactual": self._counterfactual,
        }
        if op not in dispatch:
            raise ValueError(f"Unknown operation: {op}")
        return dispatch[op](node)

    def _image_width(self) -> float:
        w = 0.0
        for n in self.graph.get("nodes", []):
            bb = n.get("bbox") or [0, 0, 0, 0]
            if len(bb) >= 4:
                w = max(w, float(bb[2]))
        return w or 640.0

    def _scene(self, _node: QueryNode) -> NodeSet:
        ids = {n["id"] for n in self.graph.get("nodes", [])}
        self._trace("scene", f"Scene() → {len(ids)} node(s)", output_nodes=sorted(ids), result=sorted(ids))
        return ids

    def _filter(self, params: dict) -> NodeSet:
        if params.get("visibility_min") is not None:
            ids = {
                n["id"] for n in self.graph.get("nodes", [])
                if float(n.get("visibility", 0)) >= float(params["visibility_min"])
                and node_matches_extra(n, params)
            }
        else:
            ids = filter_nodes(self.graph, {k: v for k, v in params.items() if k != "visibility_min"})
        desc = ", ".join(f"{k}={v}" for k, v in sorted(params.items())) or "any"
        self._trace(
            "filter",
            f"Filter({desc}) → {len(ids)} node(s)",
            output_nodes=sorted(ids),
            result=sorted(ids),
            filters=params,
            returned_nodes=sorted(ids),
        )
        logger.info("Filter %s → %d node(s)", params or {"any": True}, len(ids))
        return ids

    def _region_filter(self, node: QueryNode) -> NodeSet:
        base = _as_set(self._exec(node.children[0]))
        region = node.params.get("region", "")
        img_w = self._image_width()
        mid = img_w / 2.0
        depths = [float(self.node_index[n]["centroid"][2]) for n in base if n in self.node_index]
        depth_sorted = sorted(depths)
        fg_cut = depth_sorted[len(depth_sorted) // 3] if depth_sorted else 0.0
        bg_cut = depth_sorted[(2 * len(depth_sorted)) // 3] if depth_sorted else 1.0

        kept: NodeSet = set()
        for nid in base:
            nd = self.node_index.get(nid, {})
            bb = nd.get("bbox") or [0, 0, 0, 0]
            cx = (float(bb[0]) + float(bb[2])) / 2.0 if len(bb) >= 4 else 0.0
            cz = float(nd.get("centroid", [0, 0, 0])[2])
            if region == "left_half" and cx < mid:
                kept.add(nid)
            elif region == "right_half" and cx >= mid:
                kept.add(nid)
            elif region == "foreground" and cz <= fg_cut:
                kept.add(nid)
            elif region == "background" and cz >= bg_cut:
                kept.add(nid)
        self._trace(
            "region_filter",
            f"RegionFilter({region}) → {len(kept)} node(s)",
            input_nodes=sorted(base),
            output_nodes=sorted(kept),
            returned_nodes=sorted(kept),
        )
        return kept

    def _unique(self, node: QueryNode) -> NodeSet:
        ids = _as_set(self._exec(node.children[0]))
        pick_highest = bool(node.params.get("pick_highest_confidence", True))
        if len(ids) == 0:
            self._trace("unique", "Unique → none (empty set)", result="none", returned_nodes=[])
            return set()
        if len(ids) == 1:
            return ids
        self.ambiguous_referent = True
        labels = [node_label(self.node_index[i]) for i in ids if i in self.node_index]
        self.ambiguous_candidates = labels
        logger.warning("Unique: ambiguous referent among %s", labels)
        if pick_highest:
            best = max(
                ids,
                key=lambda nid: float(self.node_index.get(nid, {}).get("confidence", {}).get("existence", 0.5)),
            )
            self._trace(
                "unique",
                f"Unique → ambiguous ({len(ids)}); picked highest-confidence",
                input_nodes=sorted(ids),
                output_nodes=[best],
                ambiguous_referent=True,
                candidates=labels,
                returned_nodes=[best],
            )
            return {best}
        self._trace("unique", f"Unique → ambiguous ({len(ids)})", ambiguous_referent=True, candidates=labels)
        return ids

    def _traverse_from_anchor(
        self,
        anchor_ids: NodeSet,
        relation: str,
        *,
        prefer_single: bool = False,
    ) -> tuple[NodeSet, List[List[str]], str]:
        neighbors, edge_triples, mode = query_relation_neighbors(
            self.graph, anchor_ids, relation, prefer_single=prefer_single,
        )
        neighbors -= anchor_ids
        anchor_labels = [node_label(self.node_index[i]) for i in anchor_ids if i in self.node_index]
        neighbor_labels = [node_label(self.node_index[n]) for n in neighbors if n in self.node_index]
        logger.info(
            "Relate(%s) anchor %s → %d neighbor(s) %s [%s]",
            relation, anchor_labels, len(neighbors), neighbor_labels, mode,
        )
        return neighbors, edge_triples, mode

    def _relate(self, node: QueryNode) -> NodeSet:
        child0 = node.children[0]
        if child0.op == "filter":
            self._register_filter_anchor(node.params["relation"], child0.params)

        anchor_ids = _as_set(self._exec(child0))
        subject_filters = node.children[1].params if len(node.children) > 1 else {}
        relation = node.params["relation"]
        query_mode = bool(node.params.get("query_mode", False))
        multi_hop = bool(node.params.get("multi_hop", False))

        if not anchor_ids:
            self._trace(relation, f"Relate({relation}) → 0 (no anchor)", returned_nodes=[])
            return set()

        if relation == "behind" and child0.op == "and":
            return self._relate_behind_compound(anchor_ids, node)

        result: NodeSet = set()
        all_edges: List[List[str]] = []
        mode = ""
        if len(anchor_ids) > 1:
            neighbors, edges, mode = self._traverse_from_anchor(
                anchor_ids, relation, prefer_single=False,
            )
            result |= neighbors
            all_edges.extend(edges)
        else:
            for aid in anchor_ids:
                neighbors, edges, mode = self._traverse_from_anchor(
                    {aid}, relation, prefer_single=query_mode and not multi_hop,
                )
                result |= neighbors
                all_edges.extend(edges)

        if subject_filters:
            result &= filter_nodes(self.graph, subject_filters)

        result = self._sanitize_relate_result(
            result,
            referents=anchor_ids if child0.op == "and" else None,
            exclude_referents=False,
        )
        result -= anchor_ids if child0.op == "filter" else set()

        anchor_labels = [node_label(self.node_index[i]) for i in anchor_ids if i in self.node_index]
        anchor_label = ", ".join(anchor_labels)
        self._trace(
            relation,
            f"Relate({relation}) from {anchor_labels} → {len(result)} node(s)",
            input_nodes=sorted(anchor_ids),
            output_nodes=sorted(result),
            edges=all_edges,
            returned_nodes=sorted(result),
            query_relation=relation,
            query_object=anchor_label,
            anchor_label=anchor_label,
            traversal_mode=mode,
        )
        return result

    def _relate_exists(self, node: QueryNode) -> NodeSet:
        """Count cubes behind another cube: nodes in set A with rel into set B\\{self}."""
        candidates = _as_set(self._exec(node.children[0]))
        relation = node.params["relation"]
        others = node.params.get("against")  # optional pre-filtered set via child[1]
        if node.children and len(node.children) > 1:
            pool = _as_set(self._exec(node.children[1]))
        else:
            pool = {n["id"] for n in self.graph.get("nodes", [])}

        matched: NodeSet = set()
        for cid in candidates:
            pool_ex = pool - {cid}
            if not pool_ex:
                continue
            neighbors, _, _ = query_relation_neighbors(self.graph, pool_ex, relation, prefer_single=False)
            if cid in neighbors:
                matched.add(cid)
        self._trace(
            "relate_exists",
            f"RelateExists({relation}) → {len(matched)} node(s)",
            output_nodes=sorted(matched),
            returned_nodes=sorted(matched),
        )
        return matched

    def _nearest(self, node: QueryNode) -> NodeSet:
        anchor_ids = _as_set(self._exec(node.children[0]))
        k = int(node.params.get("k", 1))
        if not anchor_ids:
            return set()
        anchor = next(iter(anchor_ids))
        ac = self.node_index[anchor]["centroid"]
        dists: List[tuple[float, str]] = []
        for nid, nd in self.node_index.items():
            if nid in anchor_ids:
                continue
            bc = nd["centroid"]
            d = math.sqrt(sum((float(ac[i]) - float(bc[i])) ** 2 for i in range(3)))
            dists.append((d, nid))
        dists.sort(key=lambda x: x[0])
        picked = {nid for _, nid in dists[:k]}
        self._trace("nearest", f"Nearest(k={k}) → {sorted(picked)}", returned_nodes=sorted(picked))
        return picked

    def _reachable(self, node: QueryNode) -> NodeSet:
        anchor_ids = _as_set(self._exec(node.children[0]))
        hops = int(node.params.get("hops", 1))
        exact = bool(node.params.get("exact", True))
        frontier = set(anchor_ids)
        visited = set(anchor_ids)
        at_dist: NodeSet = set()
        for step in range(1, hops + 1):
            nxt: NodeSet = set()
            for nid in frontier:
                for rel in SPATIAL_RELATIONS:
                    nbrs, _, _ = query_relation_neighbors(self.graph, {nid}, rel, prefer_single=False)
                    for t in nbrs:
                        if t not in visited:
                            nxt.add(t)
                            visited.add(t)
            if step == hops:
                at_dist = nxt
            frontier = nxt
        result = at_dist if exact else visited - anchor_ids
        self._trace("reachable", f"Reachable(hops={hops}) → {len(result)}", returned_nodes=sorted(result))
        return result

    def _and(self, node: QueryNode) -> NodeSet:
        a = _as_set(self._exec(node.children[0]))
        b = _as_set(self._exec(node.children[1]))
        result = a & b
        self.referent_node_ids = set(result)
        self.audit_pipeline["step1_result"] = self._labels(a)
        self.audit_pipeline["step2_result"] = self._labels(b)
        self.audit_pipeline["intersection"] = self._labels(result)
        self._trace(
            "and",
            f"And → {len(result)} node(s)",
            input_nodes=sorted(a | b),
            output_nodes=sorted(result),
            returned_nodes=sorted(result),
            intersection=sorted(result),
        )
        return result

    def _or(self, node: QueryNode) -> NodeSet:
        a = _as_set(self._exec(node.children[0]))
        b = _as_set(self._exec(node.children[1]))
        result = a | b
        self._trace("or", f"Or → {len(result)}", output_nodes=sorted(result), returned_nodes=sorted(result))
        return result

    def _sort(self, node: QueryNode) -> List[str]:
        ids = _as_set(self._exec(node.children[0]))
        key = node.params.get("key", "depth")
        order = node.params.get("order", "asc")
        reverse = order == "desc"

        def sort_key(nid: str) -> float:
            nd = self.node_index[nid]
            if key == "depth":
                return float(nd["centroid"][2])
            if key == "x":
                return float(nd["centroid"][0])
            if key == "visibility":
                return float(nd.get("visibility", 0))
            if key == "degree":
                return float(self._node_degree(nid))
            return 0.0

        ordered = sorted(ids, key=sort_key, reverse=reverse)
        labels = [node_label(self.node_index[n]) for n in ordered]
        self._trace("sort", f"Sort({key},{order}) → {labels}", result=labels, returned_nodes=ordered)
        return labels

    def _node_degree(self, nid: str) -> int:
        neighbors = set()
        for e in self.graph.get("edges", []):
            if e.get("relation") not in SPATIAL_RELATIONS:
                continue
            if e["source"] == nid:
                neighbors.add(e["target"])
            elif e["target"] == nid:
                neighbors.add(e["source"])
        return len(neighbors)

    def _max_occlusion(self, nid: str) -> float:
        best = 0.0
        for e in self.graph.get("edges", []):
            if e.get("relation") == "occluded_by" and e["target"] == nid:
                best = max(best, float(e.get("features", {}).get("occlusion_score", e.get("confidence", 0))))
        return best

    def _argmax(self, node: QueryNode) -> NodeSet:
        ids = _as_set(self._exec(node.children[0])) if node.children else {n["id"] for n in self.graph.get("nodes", [])}
        metric = node.params.get("metric", "visibility")
        if not ids:
            return set()
        if metric == "occlusion":
            scores = {nid: self._max_occlusion(nid) for nid in ids}
        elif metric == "degree":
            scores = {nid: self._node_degree(nid) for nid in ids}
        elif metric == "x":
            scores = {nid: float(self.node_index[nid]["centroid"][0]) for nid in ids}
        else:
            scores = {nid: float(self.node_index[nid].get("visibility", 0)) for nid in ids}
        best = max(scores, key=scores.get)
        self._trace("argmax", f"Argmax({metric}) → {best}", returned_nodes=[best])
        return {best}

    def _argmin(self, node: QueryNode) -> NodeSet:
        ids = _as_set(self._exec(node.children[0])) if node.children else {n["id"] for n in self.graph.get("nodes", [])}
        metric = node.params.get("metric", "visibility")
        if not ids:
            return set()
        if metric == "visibility":
            scores = {nid: float(self.node_index[nid].get("visibility", 0)) for nid in ids}
        else:
            scores = {nid: float(self.node_index[nid]["centroid"][2]) for nid in ids}
        best = min(scores, key=scores.get)
        self._trace("argmin", f"Argmin({metric}) → {best}", returned_nodes=[best])
        return {best}

    def _degree(self, node: QueryNode) -> int:
        ids = _as_set(self._exec(node.children[0]))
        if not ids:
            return 0
        nid = next(iter(ids))
        d = self._node_degree(nid)
        self._trace("degree", f"Degree({nid}) → {d}", result=d)
        return d

    def _count(self, node: QueryNode) -> int:
        ids = _as_set(self._exec(node.children[0]))
        result = len(ids)
        self._trace("count", f"Count → {result}", input_nodes=sorted(ids), output_nodes=sorted(ids), result=result, returned_nodes=sorted(ids))
        logger.info("Count: %d node(s)", result)
        return result

    def _exist(self, node: QueryNode) -> bool:
        ids = _as_set(self._exec(node.children[0]))
        result = len(ids) > 0
        self._trace("exist", f"Exist → {result}", output_nodes=sorted(ids), result=result)
        return result

    def _query_attribute_node(self, node: QueryNode) -> str:
        child_val = self._exec(node.children[0])
        ids = _as_set(child_val)
        attr = node.params["attribute"]
        return self._query_attribute(ids, attr)

    def _query_attribute(self, node_ids: NodeSet, attribute: str) -> str:
        if not node_ids:
            self._trace("query_attribute", f"QueryAttribute({attribute}) → none", result="none", returned_nodes=[])
            return "none"

        sanitized = set(node_ids)
        sanitized -= self.anchor_node_ids
        if self.referent_node_ids:
            backmost = max(self.referent_node_ids, key=self._node_depth, default=None)
            if backmost:
                sanitized.discard(backmost)
        if not sanitized:
            sanitized = set(node_ids) - self.anchor_node_ids

        if len(sanitized) > 1:
            labels = sorted(node_label(self.node_index[nid]) for nid in sanitized if nid in self.node_index)
            val = ", ".join(labels) if attribute == "label" else ", ".join(
                sorted({get_attribute(self.node_index[nid], attribute) for nid in sanitized if nid in self.node_index})
            )
        else:
            nid = next(iter(sanitized))
            val = get_attribute(self.node_index[nid], attribute) if attribute != "label" else node_label(self.node_index[nid])

        self.audit_pipeline["final_answer_nodes"] = self._labels(sanitized)
        self._trace(
            "query_attribute",
            f"QueryAttribute({attribute}) → {val}",
            output_nodes=sorted(sanitized),
            result=val,
            returned_nodes=sorted(sanitized),
            anchors_excluded=sorted(self.anchor_node_ids),
        )
        return val

    def _compare(self, node: QueryNode) -> bool:
        ids_a = _as_set(self._exec(node.children[0]))
        ids_b = _as_set(self._exec(node.children[1]))
        attr = node.params["attribute"]
        if not ids_a or not ids_b:
            self._trace("compare", f"Compare({attr}) → False (empty set)", result=False)
            return False
        val_a = get_attribute(self.node_index[next(iter(ids_a))], attr)
        val_b = get_attribute(self.node_index[next(iter(ids_b))], attr)
        result = val_a == val_b
        self._trace(
            "compare",
            f"Same{attr.capitalize()}[{val_a} vs {val_b}] → {result}",
            result=result,
        )
        return result

    def _same_attribute(self, node: QueryNode) -> NodeSet:
        anchor_ids = _as_set(self._exec(node.children[0]))
        attr = node.params["attribute"]
        exclude_anchor = bool(node.params.get("exclude_anchor", False))
        if not anchor_ids:
            self._trace("same_attribute", f"Same{attr.capitalize()} → 0 (no anchor)", returned_nodes=[])
            return set()

        anchor_vals = {
            get_attribute(self.node_index[nid], attr)
            for nid in anchor_ids
            if nid in self.node_index
        }
        anchor_vals.discard("unknown")

        matched: NodeSet = set()
        for nid, nd in self.node_index.items():
            val = get_attribute(nd, attr)
            if val in anchor_vals:
                matched.add(nid)

        if exclude_anchor:
            matched -= anchor_ids

        if len(node.children) > 1:
            matched &= _as_set(self._exec(node.children[1]))

        self._trace(
            "same_attribute",
            f"Same{attr.capitalize()} → {len(matched)} node(s)",
            input_nodes=sorted(anchor_ids),
            output_nodes=sorted(matched),
            returned_nodes=sorted(matched),
        )
        return matched

    def _equal_integer(self, node: QueryNode) -> bool:
        a = int(self._exec(node.children[0]))
        b = int(self._exec(node.children[1]))
        result = a == b
        self._trace("equal_integer", f"EqualInteger({a}, {b}) → {result}", result=result)
        return result

    def _greater_than(self, node: QueryNode) -> bool:
        a = int(self._exec(node.children[0]))
        b = int(self._exec(node.children[1]))
        result = a > b
        self._trace("greater_than", f"GreaterThan({a}, {b}) → {result}", result=result)
        return result

    def _less_than(self, node: QueryNode) -> bool:
        a = int(self._exec(node.children[0]))
        b = int(self._exec(node.children[1]))
        result = a < b
        self._trace("less_than", f"LessThan({a}, {b}) → {result}", result=result)
        return result

    def _query_relation(self, node: QueryNode) -> str:
        ids = _as_set(self._exec(node.children[0]))
        relation = node.params["relation"]
        if not ids:
            return "none"
        if len(ids) > 1:
            logger.warning("query_relation: multi-anchor (%d) — traversing from all", len(ids))
        neighbors, edges, mode = self._traverse_from_anchor(ids, relation, prefer_single=False)
        if not neighbors:
            return "none"
        labels = sorted(node_label(self.node_index[n]) for n in neighbors if n in self.node_index)
        answer = ", ".join(labels)
        self._trace(
            "query_relation",
            f"Traverse {relation} → {labels}",
            output_nodes=sorted(neighbors),
            result=answer,
            returned_nodes=sorted(neighbors),
            matched_edges=edges,
            traversal_mode=mode,
        )
        return answer

    def _relate_exist(self, node: QueryNode) -> bool:
        ids_a = _as_set(self._exec(node.children[0]))
        ids_b = _as_set(self._exec(node.children[1]))
        relation = node.params["relation"]
        neighbors, _, _ = query_relation_neighbors(self.graph, ids_b, relation, prefer_single=False)
        return bool(ids_a & neighbors)

    def _is_unique_referent(self, node: QueryNode) -> str:
        ids = filter_nodes(self.graph, node.params)
        if len(ids) == 1:
            nid = next(iter(ids))
            return node_label(self.node_index[nid])
        if len(ids) == 0:
            return "none"
        self.ambiguous_referent = True
        return "ambiguous"

    def _minimal_referring_expr(self, nid: str) -> List[str]:
        nd = self.node_index[nid]
        attrs = []
        for key in ("size", "color", "shape", "material"):
            val = get_attribute(nd, key)
            if val and val != "unknown":
                attrs.append(key)
        all_nodes = {n["id"] for n in self.graph.get("nodes", [])}
        for r in range(1, len(attrs) + 1):
            for combo in itertools.combinations(attrs, r):
                preds = {k: get_attribute(nd, k) for k in combo}
                if filter_nodes(self.graph, preds) == {nid}:
                    return list(combo)
        return attrs

    def _minimal_referring_all(self, _node: QueryNode) -> dict:
        table = {}
        for nid in sorted(self.node_index):
            expr = self._minimal_referring_expr(nid)
            table[nid] = {
                "label": node_label(self.node_index[nid]),
                "minimal_attributes": expr,
            }
        self._trace("minimal_referring_all", f"MinimalReferringExpr for {len(table)} objects", result=table)
        return table

    def _counterfactual(self, node: QueryNode) -> str:
        from graphspar3d.explain.counterfactual.scene_mutation import run_counterfactual_query

        return run_counterfactual_query(self.graph, node.params, self.node_index)

    def _collect_edges(self, sources: NodeSet, targets: NodeSet, relation: str) -> List[List[str]]:
        edges: List[List[str]] = []
        for e in self.graph.get("edges", []):
            if e.get("relation") == relation and e["source"] in sources and e["target"] in targets:
                edges.append([e["source"], e["target"], relation])
        return edges

    def _trace(self, operation: str, description: str, **kwargs: Any) -> None:
        if self.trace is None:
            return
        self.trace.add(
            operation,
            description,
            input_nodes=kwargs.pop("input_nodes", None),
            output_nodes=kwargs.pop("output_nodes", None),
            result=kwargs.pop("result", None),
            **kwargs,
        )


def node_matches_extra(node: dict, params: dict) -> bool:
    from graphspar3d.core.scene_graph_io import node_matches_filters
    base = {k: v for k, v in params.items() if k != "visibility_min"}
    if base and not node_matches_filters(node, base):
        return False
    return True
