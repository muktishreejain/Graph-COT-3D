"""CLEVR-specific query compilation patterns (compare, count, exist, multi-hop)."""

from __future__ import annotations

import re
from typing import List, Optional

from graphspar3d.symgrap.query_parser import (
    QueryNode,
    _clean_object_expr,
    _compile_conjunctive_referent,
    _extract_filters,
    _split_conjunctive_relation_clauses,
    _split_on_relation,
    _wrap_unique,
)

_ATTR = r"color|shape|material|size"


def try_compile_clevr(question: str, q: str) -> Optional[QueryNode]:
    """Return AST for recognized CLEVR patterns, or None to fall through."""
    for fn in (
        _try_count_comparison,
        _try_semicolon_question,
        _try_how_many_other_same,
        _try_same_and_compare_patterns,
        _try_what_number_of,
        _try_metallic_or_count,
        _try_relational_material_query,
        _try_other_same_attribute_query,
        _try_either_or_count,
    ):
        ast = fn(question, q)
        if ast is not None:
            return ast
    return None


def _anchor(expr: str, question: str) -> QueryNode:
    return QueryNode(op="filter", params=_extract_filters(expr, question=question))


def _same(attr: str, anchor_expr: str, question: str, *, exclude_anchor: bool = False) -> QueryNode:
    return QueryNode(
        op="same_attribute",
        params={"attribute": attr, "exclude_anchor": exclude_anchor},
        children=[_anchor(anchor_expr, question)],
    )


def _compare(attr: str, left_expr: str, right_expr: str, question: str) -> QueryNode:
    return QueryNode(
        op="compare",
        params={"attribute": attr, "same": True},
        children=[enhance_object_expr(left_expr, question), enhance_object_expr(right_expr, question)],
    )


def _exist_same(attr: str, subject_expr: str, anchor_expr: str, question: str) -> QueryNode:
    subject = enhance_object_expr(subject_expr, question)
    same = _same(attr, anchor_expr, question)
    return QueryNode(op="exist", children=[QueryNode(op="and", children=[subject, same])])


def _try_semicolon_question(question: str, q: str) -> Optional[QueryNode]:
    if ";" not in q:
        return None
    setup, rest = [p.strip() for p in q.split(";", 1)]
    m = re.match(r"there is (?:a|an) (.+)$", setup)
    if not m:
        return None
    anchor_expr = m.group(1)
    anchor_node = enhance_object_expr(anchor_expr, question)

    # are there any SUBJ to the left/right of it
    for rel_name, rel_pat in (
        ("left_of", r"(?:to the )?left of"),
        ("right_of", r"(?:to the )?right of"),
        ("front_of", r"in front of|front of"),
        ("behind", r"behind"),
    ):
        m2 = re.match(rf"are there any (.+?) (?:{rel_pat}) it$", rest)
        if m2:
            subj = enhance_object_expr(m2.group(1), question)
            relate = QueryNode(
                op="relate",
                params={"relation": rel_name},
                children=[anchor_node, subj],
            )
            return QueryNode(op="exist", children=[relate])

    # does it have the same ATTR as ANCHOR
    m2 = re.match(rf"does it have the same ({_ATTR}) as (?:the )?(.+)$", rest)
    if m2:
        return _compare(m2.group(1), anchor_expr, m2.group(2), question)

    m2 = re.match(rf"is it the same ({_ATTR}) as (?:the )?(.+)$", rest)
    if m2:
        return _compare(m2.group(1), anchor_expr, m2.group(2), question)

    # what is its ATTR?
    for attr in ("color", "shape", "material", "size"):
        m2 = re.match(rf"what is its {attr}$", rest)
        if m2:
            return QueryNode(
                op="query_attribute",
                params={"attribute": attr},
                children=[_wrap_unique(anchor_node)],
            )

    return None


def _try_same_and_compare_patterns(question: str, q: str) -> Optional[QueryNode]:
    # Do A and B have the same X?
    m = re.match(rf"do (?:the )?(.+?) and (?:the )?(.+?) have the same ({_ATTR})\??$", q)
    if m:
        return _compare(m.group(3), m.group(1), m.group(2), question)

    # Does A have the same X as B? (including complex anchor expr)
    m = re.match(rf"(?:does|do) (?:the )?(.+?) have the same ({_ATTR}) as (?:the )?(.+)$", q)
    if m:
        return _compare(m.group(2), m.group(1), m.group(3), question)

    # Is the material/color/... of A the same as B
    m = re.match(rf"is the ({_ATTR}) of (?:the )?(.+?) the same as (?:the )?(.+)$", q)
    if m:
        return _compare(m.group(1), m.group(2), m.group(3), question)

    # Is there a A of the same X as B / that has the same X as B
    m = re.match(rf"is there a (.+?) (?:of|that has) the same ({_ATTR}) as (?:the )?(.+)$", q)
    if m:
        return _exist_same(m.group(2), m.group(1), m.group(3), question)

    m = re.match(rf"is there a (.+?) that has the same ({_ATTR}) as (?:the )?(.+)$", q)
    if m:
        return _exist_same(m.group(2), m.group(1), m.group(3), question)

    # Are there any (other) things/objects (that are|that have) the same X as B
    m = re.match(
        rf"are there any (?:other )?(?:things|objects)? ?(?:that are |that have )?the same ({_ATTR}) as (?:the )?(.+)$",
        q,
    )
    if m:
        return QueryNode(op="exist", children=[_same(m.group(1), m.group(2), question, exclude_anchor=True)])

    # Is there anything else that has the same X as B
    m = re.match(rf"is there anything else that has the same ({_ATTR}) as (?:the )?(.+)$", q)
    if m:
        return QueryNode(op="exist", children=[_same(m.group(1), m.group(2), question, exclude_anchor=True)])

    # Are there any A that have the same X as B
    m = re.match(rf"are there any (.+?) that have the same ({_ATTR}) as (?:the )?(.+)$", q)
    if m:
        return _exist_same(m.group(2), m.group(1), m.group(3), question)

    # Is the A the same X as the B (canonical)
    m = re.match(rf"is (?:the )?(.+?) the same ({_ATTR}) as (?:the )?(.+)$", q)
    if m:
        return _compare(m.group(2), m.group(1), m.group(3), question)

    # The other A that is the same X as B is what Y?
    m = re.match(
        rf"the other (.+?) that (?:is|has) the same ({_ATTR}) as (?:the )?(.+?) is what (color|shape|material|size)",
        q,
    )
    if m:
        same = _same(m.group(2), m.group(3), question, exclude_anchor=True)
        subj = enhance_object_expr(m.group(1), question)
        target = QueryNode(op="and", children=[subj, same])
        return QueryNode(
            op="query_attribute",
            params={"attribute": m.group(4)},
            children=[_wrap_unique(target)],
        )

    # A that is the same X as B is what Y?
    m = re.match(
        rf"(?:there is )?(?:a|an|the )?(.+?) that (?:is|has) the same ({_ATTR}) as (?:the )?(.+?)(?:;|,)? what is (?:its |the )?(color|shape|material|size)",
        q,
    )
    if m:
        same = _same(m.group(2), m.group(3), question)
        subj = enhance_object_expr(m.group(1), question)
        target = QueryNode(op="and", children=[subj, same])
        return QueryNode(
            op="query_attribute",
            params={"attribute": m.group(4)},
            children=[_wrap_unique(target)],
        )

    # What is the color of the A that is the same material as the B
    m = re.match(
        rf"what is the (color|shape|material|size) of (?:the )?(.+?) that is the same ({_ATTR}) as (?:the )?(.+)$",
        q,
    )
    if m:
        same = _same(m.group(3), m.group(4), question)
        subj = enhance_object_expr(m.group(2), question)
        target = QueryNode(op="and", children=[subj, same])
        return QueryNode(
            op="query_attribute",
            params={"attribute": m.group(1)},
            children=[_wrap_unique(target)],
        )

    return None


def _try_how_many_other_same(question: str, q: str) -> Optional[QueryNode]:
    m = re.match(
        rf"how many other (?:objects|things) are (?:there )?(?:of )?the same ({_ATTR}) as (?:the )?(.+)$",
        q,
    )
    if m:
        return QueryNode(
            op="count",
            children=[_same(m.group(1), m.group(2), question, exclude_anchor=True)],
        )
    m = re.match(rf"how many other (?:objects|things) are the same ({_ATTR}) as (?:the )?(.+)$", q)
    if m:
        return QueryNode(
            op="count",
            children=[_same(m.group(1), m.group(2), question, exclude_anchor=True)],
        )
    return None


def _try_count_comparison(question: str, q: str) -> Optional[QueryNode]:
    patterns = [
        (r"are there more (.+?) than (.+)$", "greater_than"),
        (r"are there fewer (.+?) than (.+)$", "less_than"),
        (r"are there an equal number of (.+?) and (.+)$", "equal_integer"),
        (r"is the number of (.+?) greater than the number of (.+)$", "greater_than"),
        (r"is the number of (.+?) less than the number of (.+)$", "less_than"),
    ]
    for pat, op in patterns:
        m = re.match(pat, q)
        if not m:
            continue
        left = _parse_count_expr(m.group(1), question)
        right = _parse_count_expr(m.group(2), question)
        return QueryNode(op=op, children=[QueryNode(op="count", children=[left]), QueryNode(op="count", children=[right])])
    return None


def _parse_count_expr(expr: str, question: str) -> QueryNode:
    expr = _clean_object_expr(expr)
    either = _parse_either_or(expr, question)
    if either is not None:
        return either
    return enhance_object_expr(expr, question)


def _try_metallic_or_count(question: str, q: str) -> Optional[QueryNode]:
    m = re.match(r"how many metallic objects are (.+) or (.+)$", q)
    if m:
        left = enhance_object_expr(m.group(1).strip(), question)
        right = enhance_object_expr(m.group(2).strip(), question)
        body = QueryNode(
            op="and",
            children=[QueryNode(op="filter", params={"material": "metal"}), QueryNode(op="or", children=[left, right])],
        )
        return QueryNode(op="count", children=[body])
    m = re.match(r"how many (.+?) are (.+) or (.+)$", q)
    if m:
        head = m.group(1).strip()
        if head in ("objects", "things"):
            left = enhance_object_expr(m.group(2).strip(), question)
            right = enhance_object_expr(m.group(3).strip(), question)
            return QueryNode(op="count", children=[QueryNode(op="or", children=[left, right])])
    return None


def _try_what_number_of(question: str, q: str) -> Optional[QueryNode]:
    m = re.match(rf"what number of (?:other )?(?:objects|things) are the same ({_ATTR}) as (?:the )?(.+)$", q)
    if m:
        return QueryNode(
            op="count",
            children=[_same(m.group(1), m.group(2), question, exclude_anchor=True)],
        )

    m = re.match(r"what number of (.+)$", q)
    if not m:
        return None
    expr = m.group(1).strip()
    expr = re.sub(r"\s+are there$", "", expr)
    either = _parse_either_or(expr, question)
    if either is not None:
        return QueryNode(op="count", children=[either])
    return QueryNode(op="count", children=[enhance_object_expr(expr, question)])


def _try_relational_material_query(question: str, q: str) -> Optional[QueryNode]:
    patterns = [
        (r"what is (?:the )?(?:thing|object) in front of (?:the )?(.+?) made of$", "front_of", "material"),
        (r"what is (?:the )?(?:thing|object) behind (?:the )?(.+?) made of$", "behind", "material"),
        (r"what is (?:the )?(?:thing|object) to the left of (?:the )?(.+?) made of$", "left_of", "material"),
        (r"what is (?:the )?(?:thing|object) to the right of (?:the )?(.+?) made of$", "right_of", "material"),
        (r"what is (?:the )?(?:thing|object) in front of (?:the )?(.+?) made of$", "front_of", "material"),
    ]
    for pat, rel, attr in patterns:
        m = re.match(pat, q)
        if m:
            anchor = _anchor(m.group(1), question)
            relate = QueryNode(
                op="relate",
                params={"relation": rel, "query_mode": True},
                children=[anchor, QueryNode(op="filter", params={})],
            )
            return QueryNode(
                op="query_attribute",
                params={"attribute": attr},
                children=[_wrap_unique(relate)],
            )
    return None


def _try_other_same_attribute_query(question: str, q: str) -> Optional[QueryNode]:
    m = re.match(rf"is there anything else that has the same ({_ATTR}) as (?:the )?(.+)$", q)
    if m:
        return QueryNode(op="exist", children=[_same(m.group(1), m.group(2), question, exclude_anchor=True)])
    return None


def _parse_either_or(expr: str, question: str) -> Optional[QueryNode]:
    expr = _clean_object_expr(expr)
    m = re.match(r"(?:either )?(.+?) or (.+)$", expr)
    if not m:
        return None
    left = enhance_object_expr(m.group(1).strip(), question)
    right = enhance_object_expr(m.group(2).strip(), question)
    return QueryNode(op="or", children=[left, right])


def _try_either_or_count(question: str, q: str) -> Optional[QueryNode]:
    m = re.match(r"how many (.+?) are either (.+?) or (.+)$", q)
    if m:
        head = m.group(1).strip()
        left = enhance_object_expr(m.group(2).strip(), question)
        right = enhance_object_expr(m.group(3).strip(), question)
        if head in ("objects", "things", "items"):
            return QueryNode(op="count", children=[QueryNode(op="or", children=[left, right])])
        head_f = _extract_filters(head, question=question)
        if head_f:
            combined = QueryNode(
                op="and",
                children=[QueryNode(op="filter", params=head_f), QueryNode(op="or", children=[left, right])],
            )
            return QueryNode(op="count", children=[combined])
    return None


def enhance_object_expr(expr: str, question: str) -> QueryNode:
    """Parse object expressions with recursive relative clauses."""
    expr = _clean_object_expr(expr)
    expr = re.sub(r"\s+that is\s+", " that is ", expr)

    # X that is on the left/right side of Y
    m = re.match(r"(.+?) that is on the (left|right) side of (?:the )?(.+)$", expr)
    if m:
        subj = _extract_filters(m.group(1), question=question)
        rel = "right_of" if m.group(2) == "right" else "left_of"
        anchor_node = enhance_object_expr(m.group(3), question)
        anchor_child = anchor_node if anchor_node.op == "relate" else anchor_node
        return QueryNode(
            op="relate",
            params={"relation": rel, "query_mode": True, "multi_hop": True},
            children=[anchor_child, QueryNode(op="filter", params=subj)],
        )

    split = _split_on_relation(expr)
    if split:
        subj, rel, obj = split
        subj = _clean_object_expr(subj)
        obj = _clean_object_expr(obj)
        inner_obj = enhance_object_expr(obj, question)
        subj_f = _extract_filters(subj, question=question)
        if inner_obj.op in ("relate", "and") or inner_obj.params.get("multi_hop"):
            return QueryNode(
                op="relate",
                params={"relation": rel, "query_mode": True, "multi_hop": True},
                children=[inner_obj, QueryNode(op="filter", params=subj_f)],
            )
        return QueryNode(
            op="relate",
            params={"relation": rel, "query_mode": True},
            children=[
                QueryNode(op="filter", params=_extract_filters(obj, question=question)),
                QueryNode(op="filter", params=subj_f),
            ],
        )

    clauses = _split_conjunctive_relation_clauses(expr)
    if len(clauses) >= 2:
        return _compile_conjunctive_referent(clauses, question)

    return QueryNode(op="filter", params=_extract_filters(expr, question=question))
