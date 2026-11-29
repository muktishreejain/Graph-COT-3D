"""Checkpoint path resolution — SAM2 + VGGT (+ optional Qwen)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

from graphspar3d.paths import PROJECT_ROOT


def _first_existing(*candidates: Path) -> Optional[Path]:
    for p in candidates:
        if p.exists():
            return p
    return None


def resolve_checkpoints_root(cfg: Optional[dict] = None) -> Path:
    rel = (cfg or {}).get("checkpoints_dir", "checkpoints")
    root = PROJECT_ROOT / rel
    return root if root.exists() else PROJECT_ROOT / "models" / "checkpoints"


def resolve_sam2_checkpoint(cfg: Optional[dict] = None) -> Path:
    sam_cfg = (cfg or {}).get("sam2", {})
    if sam_cfg.get("checkpoint"):
        p = PROJECT_ROOT / sam_cfg["checkpoint"]
        if p.exists():
            return p
    root = resolve_checkpoints_root(cfg)
    return _first_existing(
        root / "sam2" / "sam2.1_hiera_small.pt",
        PROJECT_ROOT / "models" / "checkpoints" / "sam2" / "sam2.1_hiera_small.pt",
    ) or (root / "sam2" / "sam2.1_hiera_small.pt")


def resolve_vggt_cache(cfg: Optional[dict] = None) -> Path:
    vggt_cfg = (cfg or {}).get("vggt", {})
    if vggt_cfg.get("local_cache"):
        return PROJECT_ROOT / vggt_cfg["local_cache"]
    root = resolve_checkpoints_root(cfg)
    return _first_existing(root / "vggt", PROJECT_ROOT / "models" / "checkpoints" / "vggt") or (root / "vggt")


def resolve_vggt_weights(cfg: Optional[dict] = None) -> Optional[Path]:
    cache = resolve_vggt_cache(cfg)
    candidates = list(cache.glob("**/model.safetensors"))
    return candidates[0] if candidates else None


def resolve_shape_classifier(cfg: Optional[dict] = None) -> Path:
    """CLEVR-trained DINOv2 linear head checkpoint."""
    attr_cfg = (cfg or {}).get("attributes", {})
    if attr_cfg.get("shape_checkpoint"):
        p = PROJECT_ROOT / attr_cfg["shape_checkpoint"]
        if p.exists():
            return p
    default = PROJECT_ROOT / "checkpoints" / "shape_classifier_best.pth"
    return default


def resolve_color_classifier(cfg: Optional[dict] = None) -> Path:
    attr_cfg = (cfg or {}).get("attributes", {})
    if attr_cfg.get("color_checkpoint"):
        return PROJECT_ROOT / attr_cfg["color_checkpoint"]
    return PROJECT_ROOT / "checkpoints" / "color_classifier_best.pth"


def resolve_material_classifier(cfg: Optional[dict] = None) -> Path:
    attr_cfg = (cfg or {}).get("attributes", {})
    if attr_cfg.get("material_checkpoint"):
        return PROJECT_ROOT / attr_cfg["material_checkpoint"]
    return PROJECT_ROOT / "checkpoints" / "material_classifier_best.pth"


def resolve_dinov2_dir(cfg: Optional[dict] = None) -> Path:
    dino_cfg = (cfg or {}).get("dinov2", {})
    if dino_cfg.get("path"):
        return PROJECT_ROOT / dino_cfg["path"]
    # DINOv2 ViT-B/14 (facebook/dinov2-base, hidden size 768), the backbone used in the paper.
    # `models/checkpoints/dinov2` is the pre-release location, kept as a fallback.
    return _first_existing(
        PROJECT_ROOT / "checkpoints" / "dinov2_vitb14",
        PROJECT_ROOT / "models" / "checkpoints" / "dinov2",
    ) or (PROJECT_ROOT / "checkpoints" / "dinov2_vitb14")


def resolve_qwen_dir(cfg: Optional[dict] = None) -> Path:
    qwen_cfg = (cfg or {}).get("qwen", {})
    if qwen_cfg.get("local_path"):
        return PROJECT_ROOT / qwen_cfg["local_path"]
    root = resolve_checkpoints_root(cfg)
    return _first_existing(
        root / "qwen" / "Qwen2.5-VL-3B",
        PROJECT_ROOT / "models" / "checkpoints" / "qwen" / "Qwen2.5-VL-3B",
    ) or (root / "qwen" / "Qwen2.5-VL-3B")


def validate_all_checkpoints(cfg: Optional[dict] = None) -> Tuple[Dict[str, str], Dict[str, str]]:
    status: Dict[str, str] = {}
    paths: Dict[str, str] = {}
    missing: List[str] = []

    sam_pt = resolve_sam2_checkpoint(cfg)
    paths["sam2"] = str(sam_pt)
    if sam_pt.exists():
        status["sam2"] = "OK"
    else:
        status["sam2"] = "MISSING"
        missing.append(f"sam2 ({sam_pt})")

    vggt_weights = resolve_vggt_weights(cfg)
    paths["vggt"] = str(vggt_weights or resolve_vggt_cache(cfg))
    if vggt_weights and vggt_weights.exists():
        status["vggt"] = "OK"
    else:
        status["vggt"] = "MISSING"
        missing.append(f"vggt (no model.safetensors under {resolve_vggt_cache(cfg)})")

    dino_dir = resolve_dinov2_dir(cfg)
    paths["dinov2"] = str(dino_dir)
    has_dino_backbone = (dino_dir / "config.json").exists() and (
        (dino_dir / "model.safetensors").exists() or (dino_dir / "pytorch_model.bin").exists()
    )
    status["dinov2_backbone"] = "OK" if has_dino_backbone else "MISSING"
    if not has_dino_backbone:
        missing.append(f"dinov2 backbone ({dino_dir}) — run python tools/setup/download_checkpoints.py")

    shape_ckpt = resolve_shape_classifier(cfg)
    paths["shape_classifier"] = str(shape_ckpt)
    status["shape_classifier"] = "OK" if shape_ckpt.exists() else "MISSING"
    if not shape_ckpt.exists():
        missing.append(
            f"shape_classifier ({shape_ckpt}) — run tools/train/train_shape_classifier.py after creating dataset"
        )

    if missing:
        raise RuntimeError("Missing checkpoints:\n  " + "\n  ".join(missing))
    return status, paths
