"""
Train OrdSpaR (ordspar/) — the trainable Relation-Aware Graph Transformer
that replaces the heuristic 3D scene graph builder.

Reuses existing pipeline run outputs (objects_3d.json / masks.json /
gt_scene_graph.json under completed Stage01-05 runs, e.g.
outputs/<run>/full/) as training data via ordspar/dataset.py — no new
dataset format, no new CLEVR loader. SAM2/VGGT/DINOv2 stay frozen; only
NodeEncoder, EdgeEncoder, RelationAwareGraphTransformer, and the
prediction heads are trained.

Example:
    python train_ordspar.py \\
        --train_run_root outputs/clevr_spatialocc_10k/full \\
        --val_run_root outputs/final_full_validation_paper/full \\
        --epochs 30 --mixed_precision
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.dinov2_encoder import Dinov2Encoder
from ordspar.dataset import OrdSpaRSceneDataset, collate_scene_sample, encode_targets
from ordspar.losses import OrdSpaRLossConfig, compute_total_loss
from ordspar.model import OrdSpaRSceneGraphModel
from utils.checkpoint_paths import resolve_dinov2_dir

logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(
    model: OrdSpaRSceneGraphModel,
    loader: DataLoader,
    device: str,
    optimizer: Optional[AdamW],
    scaler: Optional[torch.cuda.amp.GradScaler],
    loss_cfg: OrdSpaRLossConfig,
    grad_clip: float,
    grad_accum_steps: int,
    writer: Optional[SummaryWriter],
    epoch: int,
    is_train: bool,
) -> Dict[str, float]:
    model.train(is_train)
    totals = {"attribute": 0.0, "ranking": 0.0, "margin": 0.0, "occlusion": 0.0, "visibility": 0.0, "total": 0.0}
    num_steps = 0
    skipped = 0
    autocast_device = "cuda" if device.startswith("cuda") else "cpu"

    if is_train:
        optimizer.zero_grad(set_to_none=True)

    for sample in loader:
        if sample is None:
            skipped += 1
            continue

        image_width, image_height = sample.image_size
        targets = encode_targets(sample, device=device)

        with torch.set_grad_enabled(is_train):
            with torch.autocast(device_type=autocast_device, enabled=scaler is not None):
                predictions = model(sample.bundles, float(image_width), float(image_height))
                loss, components = compute_total_loss(
                    predictions,
                    targets["attributes"], targets["lat"], targets["depth"],
                    targets["occludes"], targets["occluded_by"], targets["visibility"],
                    loss_cfg,
                )

        for k, v in components.items():
            totals[k] += v
        num_steps += 1

        if is_train:
            step_loss = loss / grad_accum_steps
            if scaler is not None:
                scaler.scale(step_loss).backward()
            else:
                step_loss.backward()

            # boundary is based on num_steps (actually-processed samples), not
            # the raw loader index — skipped (too-few-matched-objects) samples
            # must not desynchronize the accumulation window.
            if num_steps % grad_accum_steps == 0:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

    if is_train and num_steps % grad_accum_steps != 0:
        # flush a partial trailing accumulation window
        if scaler is not None:
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    if skipped:
        logger.info("[OrdSpaR] skipped %d sample(s) with too few matched objects", skipped)
    if num_steps == 0:
        return totals

    avg = {k: v / num_steps for k, v in totals.items()}
    if writer is not None:
        tag_prefix = "train" if is_train else "val"
        for k, v in avg.items():
            writer.add_scalar(f"{tag_prefix}/{k}_loss", v, epoch)
    return avg


def main() -> None:
    parser = argparse.ArgumentParser(description="Train OrdSpaR (ordspar/)")
    parser.add_argument("--train_run_root", type=Path, nargs="+", required=True,
                         help="One or more completed pipeline run roots, e.g. outputs/<run>/full")
    parser.add_argument("--val_run_root", type=Path, nargs="*", default=None)
    parser.add_argument("--dinov2_dir", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=PROJECT_ROOT / "checkpoints" / "ordspar")
    parser.add_argument("--log_dir", type=Path, default=None, help="Defaults to <output_dir>/tensorboard")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument(
        "--grad_accum_steps", type=int, default=4,
        help="Effective batch size. Scenes have variable object counts (no padding), so "
             "batching is done via gradient accumulation over this many single-scene steps.",
    )
    parser.add_argument("--mixed_precision", action="store_true")
    parser.add_argument("--checkpoint_every", type=int, default=5, help="Epoch interval for periodic checkpoints")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--match_threshold_px", type=float, default=28.0)
    parser.add_argument("--num_workers", type=int, default=0)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        logger.warning("CUDA not available, falling back to CPU")
        device = "cpu"
    set_seed(args.seed)

    dinov2_dir = args.dinov2_dir or resolve_dinov2_dir()
    dinov2_encoder = Dinov2Encoder(dinov2_dir, device=device)
    dinov2_encoder.load_model()  # frozen — feature extraction only, no gradients

    train_dataset = OrdSpaRSceneDataset(args.train_run_root, dinov2_encoder, args.match_threshold_px)
    train_loader = DataLoader(
        train_dataset, batch_size=1, shuffle=True, collate_fn=collate_scene_sample, num_workers=args.num_workers,
    )
    logger.info("[OrdSpaR] train dataset: %d scenes", len(train_dataset))

    val_loader = None
    if args.val_run_root:
        val_dataset = OrdSpaRSceneDataset(args.val_run_root, dinov2_encoder, args.match_threshold_px)
        val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, collate_fn=collate_scene_sample)
        logger.info("[OrdSpaR] val dataset: %d scenes", len(val_dataset))

    model = OrdSpaRSceneGraphModel.from_dinov2_encoder(dinov2_encoder).to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler() if (args.mixed_precision and device.startswith("cuda")) else None
    loss_cfg = OrdSpaRLossConfig()

    output_dir = args.output_dir
    log_dir = args.log_dir or (output_dir / "tensorboard")
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(log_dir))

    best_val_loss = float("inf")
    history: List[dict] = []
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_metrics = run_epoch(
            model, train_loader, device, optimizer, scaler, loss_cfg,
            args.grad_clip, args.grad_accum_steps, writer, epoch, is_train=True,
        )
        log_line = f"[epoch {epoch}/{args.epochs}] train_total={train_metrics.get('total', float('nan')):.4f}"

        val_metrics = None
        if val_loader is not None:
            val_metrics = run_epoch(
                model, val_loader, device, None, None, loss_cfg,
                args.grad_clip, args.grad_accum_steps, writer, epoch, is_train=False,
            )
            log_line += f" val_total={val_metrics.get('total', float('nan')):.4f}"
        log_line += f" ({time.time() - t0:.1f}s)"
        logger.info(log_line)

        history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics})

        if epoch % args.checkpoint_every == 0 or epoch == args.epochs:
            model.save_checkpoint(output_dir / f"ordspar_epoch{epoch}.pth", epoch=epoch)

        if val_metrics is not None and val_metrics.get("total", float("inf")) < best_val_loss:
            best_val_loss = val_metrics["total"]
            model.save_checkpoint(output_dir / "ordspar_best.pth", epoch=epoch, extra={"val_loss": best_val_loss})
            logger.info("[OrdSpaR] new best val_total=%.4f — saved ordspar_best.pth", best_val_loss)

    with open(output_dir / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    dinov2_encoder.unload_model()
    writer.close()
    logger.info("[OrdSpaR] training complete — checkpoints in %s", output_dir)


if __name__ == "__main__":
    main()
