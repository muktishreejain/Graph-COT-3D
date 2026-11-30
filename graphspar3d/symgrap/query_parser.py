"""CLEVR-style question parser → operation AST."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger(__name__)

CLEVR_COLORS = ("gray", "grey", "red", "blue", "green", "yellow", "brown", "purple", "cyan")
CLEVR_SHAPES = ("cube", "sphere", "cylinder")
CLEVR_SIZES = ("large", "small")
CLEVR_MATERIALS = ("rubber", "metal")

RELATION_PATTERNS = [
    ("left_of", r"(?:to the )?left of"),
    ("right_of", r"(?:to the )?right of"),
    ("front_of", r"in front of|front of"),
    ("behind", r"behind"),
    ("above", r"on top of|above"),
    ("below", r"under|below|beneath"),
    ("near", r"next to|beside|near"),
]

RELATION_WORDS: Dict[str, str] = {
    "behind": "behind",
    "front": "front_of",
    "left": "left_of",
    "right": "right_of",
    "above": "above",
    "below": "below",
    "under": "below",
    "beneath": "below",
    "beside": "near",
    "near": "near",
}

ATTRIBUTE_QUERY_WORDS = {
    "color": ("color", "colors"),
    "shape": ("shape", "shapes"),
    "material": ("material", "materials"),
    "size": ("size", "sizes"),
}

# Lexicons include plurals and common synonyms (normalized keys → canonical value).
SHAPE_LEXICON: Dict[str, str] = {
    "cube": "cube", "cubes": "cube", "box": "cube", "boxes": "cube", "block": "cube", "blocks": "cube",
    "sphere": "sphere", "spheres": "sphere", "ball": "sphere", "balls": "sphere",
    "cylinder": "cylinder", "cylinders": "cylinder",
}
COLOR_LEXICON: Dict[str, str] = {
    **{c: c for c in CLEVR_COLORS},
    "grey": "gray",
}
MATERIAL_LEXICON: Dict[str, str] = {
    "rubber": "rubber", "metallic": "metal", "metal": "metal", "shiny": "metal",
}
SIZE_LEXICON: Dict[str, str] = {
    "large": "large", "big": "large", "small": "small", "tiny": "small",
}

EXPR_SUFFIX_RE = re.compile(
    r"\s+(?:are there|is there|in the scene|in this scene|visible|present|shown)\s*$",
    re.IGNORECASE,
)
FILLER_TOKENS = frozenset({
    "a", "an", "the", "any", "some", "other", "others", "thing", "things",
    "object", "objects", "there", "are", "is", "in", "this", "that", "scene",
    "visible", "present", "shown", "how", "many", "what", "which", "do", "does",
})


@dataclass
class QueryNode:
    """Operation AST node."""
    op: str
    params: Dict[str, Any] = field(default_factory=dict)
    children: List["QueryNode"] = field(default_factory=list)


@dataclass
class CompileReport:
    """Program-completeness check result."""
    program_incomplete: bool = False
    unconsumed_tokens: List[str] = field(default_factory=list)
    lemmatized_tokens: List[str] = field(default_factory=list)
    consumed_relations: Set[str] = field(default_factory=set)
    warnings: List[str] = field(default_factory=list)


REGION_WORDS = {
    "left_half": ("left side", "left half", "left side of the image"),
    "right_half": ("right side", "right half", "right side of the image"),
    "foreground": ("foreground", "in the foreground"),
    "background": ("background", "in the background"),
}

_RELATION_CLAUSE_RE = re.compile(
    r"(?P<rel>" + "|".join(f"(?:{pat})" for _, pat in RELATION_PATTERNS) + r")"
    r"\s+(?:the\s+)?"
    r"(?P<obj>.*?)"
    r"(?=\s+and\s+(?:" + "|".join(f"(?:{pat})" for _, pat in RELATION_PATTERNS) + r")|$)",
    re.IGNORECASE,
)

AGGREGATION_WORDS = frozenset({
    "closest", "nearest", "farthest", "highest", "lowest", "most", "fewest",
    "sorted", "sort", "rightmost", "leftmost",
})

COUNTERFACTUAL_WORDS = frozenset({
    "removed", "remove", "disappeared", "disappear", "moved", "move", "if",
})


def _normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[?.!,'\"]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text


def _singularize(token: str) -> str:
    """Lightweight English plural → singular for attribute tokens."""
    t = token.lower()
    if t in SHAPE_LEXICON or t in COLOR_LEXICON or t in MATERIAL_LEXICON or t in SIZE_LEXICON:
        return t
    if t.endswith("ies") and len(t) > 4:
        return t[:-3] + "y"
    if t.endswith("es") and t[:-2] in SHAPE_LEXICON:
        return t[:-2]
    if t.endswith("s") and len(t) > 3 and not t.endswith("ss"):
        return t[:-1]
    return t


def _normalize_token(token: str) -> str:
    t = token.lower().strip()
    t = _singularize(t)
    if t in COLOR_LEXICON:
        return COLOR_LEXICON[t]
    return t


def _lookup_shape(token: str) -> Optional[str]:
    t = _normalize_token(token)
    if t in SHAPE_LEXICON:
        return SHAPE_LEXICON[t]
    sing = _singularize(token.lower())
    return SHAPE_LEXICON.get(sing)


def _lookup_color(token: str) -> Optional[str]:
    t = _normalize_token(token)
    return COLOR_LEXICON.get(t) or COLOR_LEXICON.get(token.lower())


def _lookup_material(token: str) -> Optional[str]:
    t = token.lower()
    if t in MATERIAL_LEXICON:
        return MATERIAL_LEXICON[t]
    sing = _singularize(t)
    return MATERIAL_LEXICON.get(sing)


def _lookup_size(token: str) -> Optional[str]:
    t = token.lower()
    return SIZE_LEXICON.get(t)


def _detect_attribute_tokens(text: str) -> Dict[str, Set[str]]:
    """Return attribute kinds present in text (before filter extraction)."""
    found: Dict[str, Set[str]] = {"shape": set(), "color": set(), "material": set(), "size": set()}
    for token in text.split():
        if token in FILLER_TOKENS:
            continue
        nt = _normalize_token(token)
        if _lookup_shape(nt) or _lookup_shape(token):
            found["shape"].add(token)
        if _lookup_color(nt) or _lookup_color(token):
            found["color"].add(token)
        if _lookup_material(nt) or _lookup_material(token):
            found["material"].add(token)
        if _lookup_size(nt):
            found["size"].add(token)
    return found


def _clean_object_expr(expr: str) -> str:
    """Strip trailing filler ('are there', etc.) from object descriptions."""
    expr = expr.strip()
    expr = EXPR_SUFFIX_RE.sub("", expr)
    expr = re.sub(r"^the\s+", "", expr)
    return expr.strip()


def _extract_filters(text: str, *, question: str = "") -> dict:
    """Extract size/color/shape/material filters from object description."""
    text = _clean_object_expr(text)
    filters: dict = {}
    detected = _detect_attribute_tokens(text)

    for token in text.split():
        if token in FILLER_TOKENS:
            continue
        nt = _normalize_token(token)
        shape = _lookup_shape(nt) or _lookup_shape(token)
        if shape and "shape" not in filters:
            filters["shape"] = shape
            continue
        color = _lookup_color(nt) or _lookup_color(token)
        if color and "color" not in filters:
            filters["color"] = color
            continue
        material = _lookup_material(nt) or _lookup_material(token)
        if material and "material" not in filters:
            filters["material"] = material
            continue
        size = _lookup_size(nt)
        if size and "size" not in filters:
            filters["size"] = size

    for attr, tokens in detected.items():
        if tokens and attr not in filters:
            msg = (
                f"Attribute word(s) {sorted(tokens)} detected in {text!r} "
                f"but no {attr} filter was populated (question={question!r})"
            )
            logger.warning("Parse warning: %s", msg)

    return filters


def ast_to_program_str(node: QueryNode, depth: int = 0) -> str:
    """Human-readable program string for logging."""
    if node.op == "filter":
        if not node.params:
            return "Filter(any)"
        parts = [f"{k}=={v}" for k, v in sorted(node.params.items())]
        return f"Filter({', '.join(parts)})"
    if node.op == "scene":
        return "Scene()"
    if node.op == "region_filter":
        region = node.params.get("region", "?")
        inner = ast_to_program_str(node.children[0], depth + 1) if node.children else "Scene()"
        return f"RegionFilter({region})[{inner}]"
    if node.op == "unique":
        inner = ast_to_program_str(node.children[0], depth + 1) if node.children else "?"
        return f"Unique[{inner}]"
    if node.op == "relate":
        rel = node.params.get("relation", "?")
        anchor = ast_to_program_str(node.children[0], depth + 1) if node.children else "?"
        return f"Relate({rel})[{anchor}]"
    if node.op in ("and", "or"):
        a = ast_to_program_str(node.children[0], depth + 1) if node.children else "?"
        b = ast_to_program_str(node.children[1], depth + 1) if len(node.children) > 1 else "?"
        return f"{node.op.capitalize()}({a}, {b})"
    if node.op in ("count", "exist"):
        child = ast_to_program_str(node.children[0], depth + 1) if node.children else "?"
        return f"Count[{child}]" if node.op == "count" else f"Exist[{child}]"
    if node.op == "same_attribute":
        attr = node.params.get("attribute", "?")
        excl = node.params.get("exclude_anchor", False)
        inner = ast_to_program_str(node.children[0], depth + 1) if node.children else "?"
        tag = f"Same{attr.capitalize()}"
        if excl:
            tag += "(exclude_anchor)"
        return f"{tag}[{inner}]"
    if node.op == "compare":
        attr = node.params.get("attribute", "?")
        same = node.params.get("same", True)
        prefix = f"Same{attr.capitalize()}" if same else f"Compare{attr.capitalize()}"
        if node.children and len(node.children) >= 2:
            a = ast_to_program_str(node.children[0], depth + 1)
            b = ast_to_program_str(node.children[1], depth + 1)
            return f"{prefix}[{a} vs {b}]"
        extra = ", ".join(f"{k}={v}" for k, v in node.params.items())
        return f"compare({extra})"
    if node.op in ("equal_integer", "greater_than", "less_than"):
        a = ast_to_program_str(node.children[0], depth + 1) if node.children else "?"
        b = ast_to_program_str(node.children[1], depth + 1) if len(node.children) > 1 else "?"
        return f"{node.op}({a}, {b})"
    if node.op == "query_attribute":
        attr = node.params.get("attribute", "label")
        if node.children:
            return f"QueryAttribute({attr})[{ast_to_program_str(node.children[0], depth + 1)}]"
        return f"QueryAttribute({attr})"
    if node.op in ("argmax", "argmin", "sort", "nearest", "reachable"):
        extra = ", ".join(f"{k}={v}" for k, v in node.params.items())
        inner = ast_to_program_str(node.children[0], depth + 1) if node.children else ""
        return f"{node.op}({extra})[{inner}]" if inner else f"{node.op}({extra})"
    if node.op == "counterfactual":
        return f"Counterfactual({node.params})"
    if node.children:
        child_strs = " -> ".join(ast_to_program_str(c, depth + 1) for c in node.children)
        extra = ", ".join(f"{k}={v}" for k, v in node.params.items() if k not in ("query_mode", "multi_hop", "program_incomplete", "_compile_report", "same"))
        head = f"{node.op}({extra})" if extra else node.op
        return f"{head}[{child_strs}]"
    extra = ", ".join(f"{k}={v}" for k, v in node.params.items())
    return f"{node.op}({extra})" if extra else node.op


def _relation_phrase_to_name(phrase: str) -> Optional[str]:
    p = phrase.strip().lower()
    for rel_name, rel_pat in RELATION_PATTERNS:
        if re.fullmatch(rel_pat, p, re.IGNORECASE):
            return rel_name
    return None


def _detect_all_relations_in_question(q: str) -> List[str]:
    """Return all spatial relation names in question order."""
    found: List[tuple[int, str]] = []
    for rel_name, rel_pat in RELATION_PATTERNS:
        for m in re.finditer(rf"\b(?:{rel_pat})\b", q, re.IGNORECASE):
            found.append((m.start(), rel_name))
    found.sort(key=lambda x: x[0])
    ordered: List[str] = []
    for _, rel in found:
        if not ordered or ordered[-1] != rel or True:
            ordered.append(rel)
    return ordered


def _detect_relation_in_question(q: str) -> Optional[str]:
    """Return first spatial relation name in question (legacy helper)."""
    rels = _detect_all_relations_in_question(q)
    return rels[0] if rels else None


def _split_conjunctive_relation_clauses(text: str) -> List[tuple[str, str]]:
    """
    Parse conjunctive relation text into [(rel_name, object_expr), ...].

    Example: 'left of the large red sphere and in front of the large green cube'
    """
    text = _clean_object_expr(text)
    clauses: List[tuple[str, str]] = []
    for m in _RELATION_CLAUSE_RE.finditer(text):
        rel_name = _relation_phrase_to_name(m.group("rel"))
        if not rel_name:
            continue
        obj_expr = _clean_object_expr(m.group("obj"))
        if obj_expr:
            clauses.append((rel_name, obj_expr))
    return clauses


def _make_relate_node(relation: str, anchor_expr: str, question: str) -> QueryNode:
    anchor = QueryNode(op="filter", params=_extract_filters(anchor_expr, question=question))
    return QueryNode(
        op="relate",
        params={"relation": relation},
        children=[anchor, QueryNode(op="filter", params={})],
    )


def _fold_and(nodes: List[QueryNode]) -> QueryNode:
    if not nodes:
        return QueryNode(op="filter", params={})
    acc = nodes[0]
    for n in nodes[1:]:
        acc = QueryNode(op="and", children=[acc, n])
    return acc


def _compile_conjunctive_referent(clauses: List[tuple[str, str]], question: str) -> QueryNode:
    """And(Relate(r1)[Filter(o1)], Relate(r2)[Filter(o2)], ...)."""
    relate_nodes = [_make_relate_node(rel, obj, question) for rel, obj in clauses]
    return _fold_and(relate_nodes)


def _compile_conjunctive_relational_query(
    outer_rel: str,
    inner_clauses: List[tuple[str, str]],
    question: str,
    attribute: str = "label",
) -> QueryNode:
    """QueryAttribute(attr)[ Relate(outer)[ And(inner clauses...) ] ]."""
    referent = _compile_conjunctive_referent(inner_clauses, question)
    outer = QueryNode(
        op="relate",
        params={"relation": outer_rel, "query_mode": True, "multi_hop": True},
        children=[referent, QueryNode(op="filter", params={})],
    )
    return QueryNode(op="query_attribute", params={"attribute": attribute}, children=[outer])


def _make_relational_query(
    relation: str,
    anchor_expr: str,
    question: str,
    attribute: str = "label",
) -> QueryNode:
    """Compile: query_attribute(attr)[ Relate(R)[ Filter(anchor) ] ]."""
    anchor = QueryNode(
        op="filter",
        params=_extract_filters(anchor_expr, question=question),
    )
    relate = QueryNode(
        op="relate",
        params={"relation": relation, "query_mode": True},
        children=[anchor, QueryNode(op="filter", params={})],
    )
    return QueryNode(op="query_attribute", params={"attribute": attribute}, children=[relate])


def _ast_consumed_relations(node: QueryNode) -> Set[str]:
    rels: Set[str] = set()
    if node.op in ("relate", "query_relation", "relate_exist", "relate_exists", "counterfactual") and node.params.get("relation"):
        rels.add(str(node.params["relation"]))
    if node.op == "region_filter" and node.params.get("region"):
        rels.add(str(node.params["region"]))
    for child in node.children:
        rels |= _ast_consumed_relations(child)
    return rels


def _ast_has_relational_op(node: QueryNode) -> bool:
    if node.op in ("relate", "query_relation", "region_filter", "nearest", "reachable", "relate_exists"):
        return True
    return any(_ast_has_relational_op(c) for c in node.children)


def lemmatize_question_tokens(question: str) -> List[str]:
    q = _normalize(question)
    return [_normalize_token(t) for t in q.split() if t not in FILLER_TOKENS]


def _detect_region_in_question(q: str) -> Optional[str]:
    """Detect image-region words; ignore substrings that are spatial relation phrases."""
    masked = q
    for _, rel_pat in RELATION_PATTERNS:
        masked = re.sub(rf"\b(?:{rel_pat})\b", " ", masked, flags=re.IGNORECASE)
    masked = re.sub(r"\b(left|right) side of\b", " ", masked)
    for region, phrases in REGION_WORDS.items():
        for phrase in phrases:
            if phrase in masked:
                return region
    return None


def _ast_consumed_filters(node: QueryNode) -> Dict[str, str]:
    """First filter value per attribute (legacy)."""
    values = _ast_consumed_filter_values(node)
    return {k: next(iter(vs)) for k, vs in values.items() if vs}


def _ast_consumed_filter_values(node: QueryNode) -> Dict[str, Set[str]]:
    """All filter values per attribute across the AST."""
    values: Dict[str, Set[str]] = {k: set() for k in ("size", "color", "shape", "material")}
    if node.op == "filter":
        for k, v in node.params.items():
            if k in values:
                values[k].add(str(v))
    if node.op == "same_attribute":
        for child in node.children:
            child_vals = _ast_consumed_filter_values(child)
            for k, vs in child_vals.items():
                values[k] |= vs
    if node.op == "counterfactual":
        for key in ("subject", "reference"):
            sub = node.params.get(key, {})
            if isinstance(sub, dict):
                for k, v in sub.items():
                    if k in values:
                        values[k].add(str(v))
    for child in node.children:
        child_vals = _ast_consumed_filter_values(child)
        for k, vs in child_vals.items():
            values[k] |= vs
    return values


def _token_attribute_value(token: str) -> Optional[tuple[str, str]]:
    """Return (attr_kind, canonical_value) if token is an attribute word."""
    nt = _normalize_token(token)
    shape = _lookup_shape(nt) or _lookup_shape(token)
    if shape:
        return "shape", shape
    color = _lookup_color(nt) or _lookup_color(token)
    if color:
        return "color", color
    material = _lookup_material(nt) or _lookup_material(token)
    if material:
        return "material", material
    size = _lookup_size(nt)
    if size:
        return "size", size
    return None


def validate_program_completeness(question: str, ast: QueryNode) -> CompileReport:
    """Check every recognized content word is consumed by the compiled program."""
    q = _normalize(question)
    report = CompileReport(lemmatized_tokens=lemmatize_question_tokens(question))
    detected_rels = _detect_all_relations_in_question(q)
    consumed_rel = _ast_consumed_relations(ast)
    report.consumed_relations = consumed_rel

    for rel in detected_rels:
        if rel not in consumed_rel:
            msg = f"relation {rel!r} not in program"
            if rel not in report.unconsumed_tokens:
                report.unconsumed_tokens.append(rel)
            report.warnings.append(msg)
            report.program_incomplete = True
            logger.warning("Program completeness: %s — %s", msg, ast_to_program_str(ast))

    detected_attrs = _detect_attribute_tokens(q)
    consumed_values = _ast_consumed_filter_values(ast)
    for attr, tokens in detected_attrs.items():
        for t in sorted(tokens):
            mapped = _token_attribute_value(t)
            if not mapped:
                continue
            kind, val = mapped
            if val not in consumed_values.get(kind, set()):
                if t not in report.unconsumed_tokens:
                    report.unconsumed_tokens.append(t)
                msg = f"{kind}={val!r} from token {t!r} not in any Filter"
                report.warnings.append(msg)
                report.program_incomplete = True
                logger.warning("Program completeness: %s (program=%s)", msg, ast_to_program_str(ast))

    region = _detect_region_in_question(q)
    if region and not any(c.op == "region_filter" for c in _walk_ast(ast)):
        if region not in report.unconsumed_tokens:
            report.unconsumed_tokens.append(region)
        report.warnings.append(f"region {region!r} not compiled")
        report.program_incomplete = True
        logger.warning("Program completeness: region %r not in program", region)

    if detected_rels and not _ast_has_relational_op(ast):
        report.program_incomplete = True
        report.warnings.append("relation phrase(s) missing from AST")

    if ast.op == "query_attribute" and detected_rels and not _ast_has_relational_op(ast):
        report.program_incomplete = True
        report.warnings.append("trivial attribute read with unconsumed relation")

    ast.params["program_incomplete"] = report.program_incomplete
    ast.params["_compile_report"] = report
    return report


def _walk_ast(node: QueryNode) -> List[QueryNode]:
    out = [node]
    for c in node.children:
        out.extend(_walk_ast(c))
    return out


def _wrap_unique(child: QueryNode, *, pick_highest: bool = True) -> QueryNode:
    return QueryNode(
        op="unique",
        params={"pick_highest_confidence": pick_highest},
        children=[child],
    )


def parse_question(question: str) -> QueryNode:
    """
    Parse a CLEVR-style question into an operation tree.

    Supported patterns:
        - How many {obj} [relation {obj2}]?
        - Are there any {obj}?
        - Is there a {obj}?
        - What {attr} is [the {obj} [relation {obj2}]]?
        - Is the {obj} the same {attr} as the {obj2}?
        - Is the {obj} {relation} the {obj2}?
    """
    q = _normalize(question)

    # Counterfactual: rightmost after removal
    m = re.match(
        r"if the (.+?) (?:were removed|was removed|disappeared).*(?:becomes? the )?rightmost",
        q,
    )
    if m:
        ast = QueryNode(
            op="counterfactual",
            params={
                "action": "remove",
                "subject": _extract_filters(m.group(1), question=question),
                "metric": "rightmost",
            },
        )
        return _finalize_parse(question, ast)

    m = re.match(r"if the (.+?) (?:were removed|was removed).*(?:becomes? visible|become visible)", q)
    if m:
        ast = QueryNode(
            op="counterfactual",
            params={
                "action": "remove",
                "subject": _extract_filters(m.group(1), question=question),
                "query": "visibility_gained",
            },
        )
        return _finalize_parse(question, ast)

    m = re.match(
        r"if the (.+?) moved (behind|in front of|left of|right of) the (.+?).*relations would change",
        q,
    )
    if m:
        rel_map = {"behind": "behind", "in front of": "front_of", "left of": "left_of", "right of": "right_of"}
        ast = QueryNode(
            op="counterfactual",
            params={
                "action": "move",
                "subject": _extract_filters(m.group(1), question=question),
                "reference": _extract_filters(m.group(3), question=question),
                "relation": rel_map.get(m.group(2), m.group(2)),
                "query": "relations_changed",
            },
        )
        return _finalize_parse(question, ast)

    from graphspar3d.symgrap.clevr_compiler import try_compile_clevr

    clevr_ast = try_compile_clevr(question, q)
    if clevr_ast is not None:
        return _finalize_parse(question, clevr_ast)

    # Conjunctive referent: what is REL the object that is REL1 X and REL2 Y ...
    for outer_rel, outer_pat in RELATION_PATTERNS:
        m = re.match(rf"what is (?:{outer_pat}) the object that is (.+)$", q)
        if m:
            inner_text = m.group(1).strip()
            clauses = _split_conjunctive_relation_clauses(inner_text)
            if len(clauses) >= 2:
                ast = _compile_conjunctive_relational_query(outer_rel, clauses, question)
                return _finalize_parse(question, ast)
            if len(clauses) == 1:
                rel_name, obj_expr = clauses[0]
                inner = _make_relate_node(rel_name, obj_expr, question)
                inner.params["multi_hop"] = True
                outer = QueryNode(
                    op="relate",
                    params={"relation": outer_rel, "query_mode": True, "multi_hop": True},
                    children=[inner, QueryNode(op="filter", params={})],
                )
                ast = QueryNode(op="query_attribute", params={"attribute": "label"}, children=[outer])
                return _finalize_parse(question, ast)

    # Multi-hop single-clause fallback (what is behind the object that is left of X)
    for rel_name, rel_pat in RELATION_PATTERNS:
        for rel2_name, rel2_pat in RELATION_PATTERNS:
            m = re.match(
                rf"what is (?:{rel_pat}) the object that is (?:{rel2_pat}) (?:the )?(.+)$",
                q,
            )
            if m:
                inner = _make_relate_node(rel2_name, m.group(1), question)
                inner.params["multi_hop"] = True
                outer = QueryNode(
                    op="relate",
                    params={"relation": rel_name, "query_mode": True, "multi_hop": True},
                    children=[inner, QueryNode(op="filter", params={})],
                )
                ast = QueryNode(op="query_attribute", params={"attribute": "label"}, children=[outer])
                return _finalize_parse(question, ast)

    # Conjunctive without outer wrapper: objects left of X and behind Y
    for rel_name, rel_pat in RELATION_PATTERNS:
        m = re.match(rf"what is (?:{rel_pat}) (.+)$", q)
        if m:
            clauses = _split_conjunctive_relation_clauses(m.group(1))
            if len(clauses) >= 2:
                referent = _compile_conjunctive_referent(clauses, question)
                outer = QueryNode(
                    op="relate",
                    params={"relation": rel_name, "query_mode": True, "multi_hop": True},
                    children=[referent, QueryNode(op="filter", params={})],
                )
                ast = QueryNode(op="query_attribute", params={"attribute": "label"}, children=[outer])
                return _finalize_parse(question, ast)

    # Closest / nearest
    m = re.match(r"which object is (?:closest|nearest) to the (.+)$", q)
    if m:
        anchor = _wrap_unique(QueryNode(op="filter", params=_extract_filters(m.group(1), question=question)))
        nearest = QueryNode(op="nearest", params={"k": 1}, children=[anchor])
        ast = QueryNode(op="query_attribute", params={"attribute": "label"}, children=[nearest])
        return _finalize_parse(question, ast)

    # Region counting
    m = re.match(r"how many (.+?) are on the (left|right) (?:side )?of the image", q)
    if m:
        region = "left_half" if m.group(2) == "left" else "right_half"
        filt = QueryNode(op="filter", params=_extract_filters(m.group(1), question=question))
        region_node = QueryNode(op="region_filter", params={"region": region}, children=[QueryNode(op="scene")])
        ast = QueryNode(op="count", children=[QueryNode(op="and", children=[filt, region_node])])
        return _finalize_parse(question, ast)

    # Cubes behind another cube
    if re.search(r"how many cubes are behind another cube", q):
        cubes = QueryNode(op="filter", params={"shape": "cube"})
        ast = QueryNode(
            op="count",
            children=[QueryNode(op="relate_exists", params={"relation": "behind"}, children=[cubes])],
        )
        return _finalize_parse(question, ast)

    # Visible metallic count
    if re.search(r"how many metallic objects are visible", q):
        ast = QueryNode(
            op="count",
            children=[QueryNode(op="filter", params={"material": "metal", "visibility_min": 0.1})],
        )
        return _finalize_parse(question, ast)

    # Count
    m = re.match(r"how many (.+)$", q)
    if m:
        ast = _parse_count_or_exist("count", m.group(1), question)
        return _finalize_parse(question, ast)

    # Exist
    m = re.match(r"(?:are there any|is there a|is there an) (.+)$", q)
    if m:
        ast = _parse_count_or_exist("exist", m.group(1), question)
        return _finalize_parse(question, ast)

    # Compare same attribute
    m = re.match(r"is the (.+?) the same (color|shape|material|size) as the (.+)$", q)
    if m:
        return _finalize_parse(question, QueryNode(
            op="compare",
            params={"attribute": m.group(2), "same": True},
            children=[
                QueryNode(op="filter", params=_extract_filters(m.group(1), question=question)),
                QueryNode(op="filter", params=_extract_filters(m.group(3), question=question)),
            ],
        ))

    # Relation existence: Is the X left of the Y?
    m = re.match(r"is the (.+?) (?:that is )?(?:(?:to the )?left of|(?:to the )?right of|in front of|front of|behind) the (.+)$", q)
    if m:
        split = _split_on_relation(f"{m.group(0).replace('is the ', '')}")
        if split:
            subj, rel, obj = split
            return _finalize_parse(question, QueryNode(
                op="relate_exist",
                params={"relation": rel},
                children=[
                    QueryNode(op="filter", params=_extract_filters(subj, question=question)),
                    QueryNode(op="filter", params=_extract_filters(obj, question=question)),
                ],
            ))

    # Relational: what/which (object) is RELATION [the] DESCRIPTOR?
    for rel_name, rel_pat in RELATION_PATTERNS:
        for prefix in (
            rf"what is (?:{rel_pat}) (?:the )?(.+)$",
            rf"what is the object (?:{rel_pat}) (?:the )?(.+)$",
            rf"what object is (?:{rel_pat}) (?:the )?(.+)$",
            rf"which object is (?:{rel_pat}) (?:the )?(.+)$",
            rf"which (?:object )?is (?:{rel_pat}) (?:the )?(.+)$",
        ):
            m = re.match(prefix, q)
            if m:
                ast = _make_relational_query(rel_name, m.group(1), question)
                return _finalize_parse(question, ast)

    # What occludes [the] OBJECT?
    m = re.match(r"what occludes (?:the )?(.+)$", q)
    if m:
        anchor = QueryNode(op="filter", params=_extract_filters(m.group(1), question=question))
        return _finalize_parse(question, QueryNode(
            op="query_relation",
            params={"relation": "occluded_by", "direction": "outgoing"},
            children=[anchor],
        ))

    # What overlaps [the] OBJECT?
    m = re.match(r"what overlaps (?:the )?(.+)$", q)
    if m:
        anchor = QueryNode(op="filter", params=_extract_filters(m.group(1), question=question))
        return _finalize_parse(question, QueryNode(
            op="query_relation",
            params={"relation": "overlap", "direction": "outgoing"},
            children=[anchor],
        ))

    # Attribute + relation: What color is behind the red cylinder?
    for attr, words in ATTRIBUTE_QUERY_WORDS.items():
        for w in words:
            for rel_name, rel_pat in RELATION_PATTERNS:
                m = re.match(rf"what {w} is (?:{rel_pat}) (?:the )?(.+)$", q)
                if m:
                    anchor = QueryNode(op="filter", params=_extract_filters(m.group(1), question=question))
                    target = QueryNode(op="filter", params={})
                    return _finalize_parse(question, QueryNode(
                        op="query_attribute",
                        params={"attribute": attr},
                        children=[
                            QueryNode(
                                op="relate",
                                params={"relation": rel_name, "query_mode": True},
                                children=[anchor, target],
                            ),
                        ],
                    ))

    # How many X are RELATION the Y?
    for rel_name, rel_pat in RELATION_PATTERNS:
        m = re.match(rf"how many (.+?) are (?:{rel_pat}) (?:the )?(.+)$", q)
        if m:
            subj = QueryNode(op="filter", params=_extract_filters(m.group(1), question=question))
            anchor = QueryNode(op="filter", params=_extract_filters(m.group(2), question=question))
            relate = QueryNode(op="relate", params={"relation": rel_name}, children=[anchor, subj])
            ast = QueryNode(op="count", children=[relate])
            return _finalize_parse(question, ast)

    # Singular relational attribute: what color is the object behind the green cube?
    for attr, words in ATTRIBUTE_QUERY_WORDS.items():
        for w in words:
            for rel_name, rel_pat in RELATION_PATTERNS:
                m = re.match(rf"what {w} is the object (?:{rel_pat}) (?:the )?(.+)$", q)
                if m:
                    anchor = QueryNode(op="filter", params=_extract_filters(m.group(1), question=question))
                    relate = QueryNode(
                        op="relate",
                        params={"relation": rel_name, "query_mode": True},
                        children=[anchor, QueryNode(op="filter", params={})],
                    )
                    ast = QueryNode(
                        op="query_attribute",
                        params={"attribute": attr},
                        children=[_wrap_unique(relate)],
                    )
                    return _finalize_parse(question, ast)

    # Which objects are RELATION the X? (set-valued)
    for rel_name, rel_pat in RELATION_PATTERNS:
        m = re.match(rf"which objects are (?:{rel_pat}) (?:the )?(.+)$", q)
        if m:
            anchor = QueryNode(op="filter", params=_extract_filters(m.group(1), question=question))
            ast = QueryNode(
                op="query_relation",
                params={"relation": rel_name},
                children=[anchor],
            )
            return _finalize_parse(question, ast)

    # Attribute query: What color/shape/... is ...
    for attr, words in ATTRIBUTE_QUERY_WORDS.items():
        for w in words:
            m = re.match(rf"what {w} is the (.+)$", q)
            if m:
                target = _parse_object_expr(m.group(1), question)
                if target.op == "filter":
                    target = _wrap_unique(target)
                ast = QueryNode(op="query_attribute", params={"attribute": attr}, children=[target])
                return _finalize_parse(question, ast)

            m = re.match(rf"what {w} is (.+)$", q)
            if m:
                target = _parse_object_expr(m.group(1), question)
                ast = QueryNode(op="query_attribute", params={"attribute": attr}, children=[target])
                return _finalize_parse(question, ast)

            m = re.match(rf"what is the {w} of (?:the )?(.+)$", q)
            if m:
                target = _wrap_unique(_parse_object_expr(m.group(1), question))
                ast = QueryNode(op="query_attribute", params={"attribute": attr}, children=[target])
                return _finalize_parse(question, ast)

    # Fallback: never silently ignore a detected relation
    detected_rel = _detect_relation_in_question(q)
    if detected_rel:
        remainder = q
        for _, rel_pat in RELATION_PATTERNS:
            remainder = re.sub(rf"\b(?:{rel_pat})\b", " ", remainder)
        remainder = re.sub(r"\b(?:what|which|object|is|the|a|an)\b", " ", remainder)
        remainder = _clean_object_expr(remainder.strip())
        if remainder:
            ast = _make_relational_query(detected_rel, remainder, question)
            logger.warning(
                "Relational fallback compiler used for %r → %s",
                question,
                ast_to_program_str(ast),
            )
            return _finalize_parse(question, ast)
        logger.warning(
            "Relation %r detected but no anchor descriptor parsed from %r",
            detected_rel,
            question,
        )

    ast = QueryNode(
        op="query_attribute",
        params={"attribute": "label", "_label_fallback": True},
        children=[QueryNode(op="filter", params=_extract_filters(q, question=question))],
    )
    report = validate_program_completeness(question, ast)
    report.program_incomplete = True
    report.warnings.append("label_fallback_refused")
    ast.params["program_incomplete"] = True
    ast.params["_compile_report"] = report
    logger.warning("Compilation failed for %r — returning incomplete (no label fallback)", question)
    return ast


def _finalize_parse(question: str, ast: QueryNode) -> QueryNode:
    report = validate_program_completeness(question, ast)
    logger.info(
        "Parsed program: %s (incomplete=%s, unconsumed=%s)",
        ast_to_program_str(ast),
        report.program_incomplete,
        report.unconsumed_tokens,
    )
    return ast


def _parse_count_or_exist(op: str, expr: str, question: str = "") -> QueryNode:
    from graphspar3d.symgrap.clevr_compiler import _parse_either_or

    either = _parse_either_or(expr, question)
    if either is not None:
        return QueryNode(op=op, children=[either])
    child = _parse_object_expr(expr, question)
    return QueryNode(op=op, children=[child])


def _parse_object_expr(expr: str, question: str = "") -> QueryNode:
    """Parse object expression, optionally with spatial relation."""
    from graphspar3d.symgrap.clevr_compiler import enhance_object_expr

    return enhance_object_expr(expr, question)


def _split_on_relation(text: str) -> Optional[tuple]:
    """Split 'X that is RELATION the Y' or 'X RELATION the Y'."""
    for rel_name, pattern in RELATION_PATTERNS:
        m = re.search(rf"(.+?)\s+(?:that is\s+)?(?:{pattern})\s+(?:the\s+)?(.+)", text)
        if m:
            return m.group(1).strip(), rel_name, m.group(2).strip()
    return None
