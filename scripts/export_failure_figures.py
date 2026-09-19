#!/usr/bin/env python3
"""Export annotated failure-case figures for the paper."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "paper" / "figures" / "failure_cases"
EVAL_ROOT = PROJECT_ROOT / "outputs" / "clevr_spatialocc_10k" / "full"
COGENT_EVAL = PROJECT_ROOT / "outputs" / "cogent_spatialocc_10k" / "full"

CASES = [
    {
        "id": "a_over_detection_000006",
        "title": "(a) Over-detection — CLEVR_val_000006",
        "image": PROJECT_ROOT / "data/CLEVR_v1.0/images/val/CLEVR_val_000006.png",
        "eval_dir": EVAL_ROOT / "image_000006",
        "highlight": ["obj_00"],
        "question": "How many objects are to the left of the blue cube?",
        "gt": "2",
        "pred": "3",
        "note": "Full-frame phantom mask (obj_00) corrupts spatial count.",
        "root_cause": "A_object_over_detection",
    },
    {
        "id": "b_missing_anchor_000023",
        "title": "(b) Missing anchor — CLEVR_val_000023",
        "image": PROJECT_ROOT / "data/CLEVR_v1.0/images/val/CLEVR_val_000023.png",
        "eval_dir": EVAL_ROOT / "image_000023",
        "highlight": ["obj_04", "obj_07"],
        "question": "How many objects are to the left of the yellow sphere?",
        "gt": "2",
        "pred": "0",
        "note": "Yellow sphere mislabeled as yellow cylinder; filter_yellow_sphere is empty.",
        "root_cause": "A_object_under_detection + shape error",
    },
    {
        "id": "c_phantom_cylinder_000001",
        "title": "(c) Phantom instance — CLEVR_val_000001",
        "image": PROJECT_ROOT / "data/CLEVR_v1.0/images/val/CLEVR_val_000001.png",
        "eval_dir": EVAL_ROOT / "image_000001",
        "highlight": ["obj_01"],
        "question": "How many objects are to the right of the purple sphere?",
        "gt": "1",
        "pred": "2",
        "note": "Spurious large gray cylinder (11 pred vs 10 GT objects).",
        "root_cause": "A_object_over_detection",
    },
    {
        "id": "d_missing_occlusion_000000",
        "title": "(d) Missing occlusion — CLEVR_val_000000",
        "image": PROJECT_ROOT / "data/CLEVR_v1.0/images/val/CLEVR_val_000000.png",
        "eval_dir": EVAL_ROOT / "image_000000",
        "highlight": ["obj_04", "obj_02"],
        "question": "Is there an object occluded by the green cylinder?",
        "gt": "yes",
        "pred": "no",
        "note": "Green cylinder detected but occludes edge to purple sphere is missing.",
        "root_cause": "Missing occlusion edge (recall-limited graph)",
    },
    {
        "id": "e_shape_error_000003",
        "title": "(e) Shape error — CLEVR_val_000003",
        "image": PROJECT_ROOT / "data/CLEVR_v1.0/images/val/CLEVR_val_000003.png",
        "eval_dir": EVAL_ROOT / "image_000003",
        "highlight": [],
        "question": "What objects are to the left of the yellow sphere?",
        "gt": "brown cylinder; brown cylinder; gray cube",
        "pred": "brown cylinder; brown cylinder; gray cylinder",
        "note": "Gray cube misclassified as gray cylinder in list answer.",
        "root_cause": "A_object_over_detection + shape confusion",
    },
    {
        "id": "f_cogent_attribute_valB_000020",
        "title": "(f) CoGenT attribute — CLEVR_valB_000020",
        "image": PROJECT_ROOT / "data/CLEVR_CoGenT_v1.0/images/valB/CLEVR_valB_000020.png",
        "eval_dir": COGENT_EVAL / "image_000020",
        "highlight": [],
        "question": "What becomes visible if the green sphere is removed?",
        "gt": "yellow cylinder",
        "pred": "yellow cube",
        "note": "Attribute/size confusion on CoGenT (attribute-filter failures dominate).",
        "root_cause": "C_attribute_filter",
    },
]

COLOR_HEX = {
    "red": "#FF4444", "green": "#44BB44", "blue": "#4466FF", "yellow": "#EEEE22",
    "purple": "#BB44FF", "cyan": "#22EEFF", "brown": "#AA6622", "gray": "#AAAAAA",
    "unknown": "#DDDDDD",
}


def _node_color(node: dict) -> str:
    return COLOR_HEX.get(str(node.get("color", "unknown")).lower(), "#DDDDDD")


def render_case(case: dict) -> Path:
    sg_path = case["eval_dir"] / "05_scene_graph" / "scene_graph.json"
    if not sg_path.exists():
        sg_path = case["eval_dir"] / "scene_graph.json"
    sg = json.loads(sg_path.read_text(encoding="utf-8"))
    nodes = sg.get("nodes", [])
    highlight = set(case.get("highlight", []))

    image = Image.open(case["image"]).convert("RGB")
    fig = plt.figure(figsize=(14, 8), dpi=150)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 0.85], wspace=0.05)
    ax_img = fig.add_subplot(gs[0, 0])
    ax_txt = fig.add_subplot(gs[0, 1])
    ax_img.imshow(image)
    ax_img.axis("off")
    ax_img.set_title(case["title"], fontsize=12, fontweight="bold", pad=8)

    for node in nodes:
        nid = node["id"]
        x1, y1, x2, y2 = [float(v) for v in node.get("bbox", [0, 0, 1, 1])]
        is_bad = nid in highlight
        edgecolor = "#FF2222" if is_bad else _node_color(node)
        linewidth = 3.5 if is_bad else 2.0
        rect = mpatches.Rectangle(
            (x1, y1), x2 - x1, y2 - y1,
            linewidth=linewidth, edgecolor=edgecolor, facecolor="none",
        )
        ax_img.add_patch(rect)
        label = f"{nid}: {node.get('label', 'object')}"
        ax_img.text(
            x1, max(y1 - 4, 2), label,
            color=edgecolor, fontsize=8, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.85, edgecolor=edgecolor),
        )

    gt_nodes = []
    gt_path = case["eval_dir"] / "gt_scene_graph.json"
    if gt_path.exists():
        gt_sg = json.loads(gt_path.read_text(encoding="utf-8"))
        gt_nodes = [n.get("label", "") for n in gt_sg.get("nodes", [])]

    pred_nodes = [n.get("label", "") for n in nodes]
    lines = [
        f"Root cause: {case['root_cause']}",
        "",
        f"Q: {case['question']}",
        f"GT answer: {case['gt']}",
        f"Pred answer: {case['pred']}",
        "",
        f"GT objects ({len(gt_nodes)}):",
        "  " + "; ".join(gt_nodes) if gt_nodes else "  (n/a)",
        "",
        f"Pred objects ({len(pred_nodes)}):",
        "  " + "; ".join(pred_nodes),
        "",
        case["note"],
    ]
    ax_txt.axis("off")
    ax_txt.text(
        0.0, 1.0, "\n".join(lines), va="top", ha="left", fontsize=10,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#F8F8F8", edgecolor="#CCCCCC"),
    )

    out_path = OUT_DIR / f"{case['id']}.png"
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for case in CASES:
        p = render_case(case)
        paths.append(p)
        print(p)
    # also copy raw input images alongside for convenience
    raw_dir = OUT_DIR / "raw_inputs"
    raw_dir.mkdir(exist_ok=True)
    for case in CASES:
        src = Path(case["image"])
        dst = raw_dir / src.name
        if not dst.exists():
            dst.write_bytes(src.read_bytes())
        print("raw:", dst)
    print(f"\nExported {len(paths)} failure figures to {OUT_DIR}")


if __name__ == "__main__":
    main()
