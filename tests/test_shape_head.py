"""MuseP shape head: output dimensions and checkpoint save / load round trip (CPU, no weights needed)."""

from __future__ import annotations

import torch

from graphspar3d.musep.models.shape_classifier import CLEVR_SHAPES, ShapeLinearHead


def test_head_output_dimensions():
    head = ShapeLinearHead(in_dim=768, n_classes=len(CLEVR_SHAPES))
    out = head(torch.randn(4, 768))
    assert out.shape == (4, 3)
    assert list(CLEVR_SHAPES) == ["cube", "sphere", "cylinder"]


def test_checkpoint_round_trip(tmp_path):
    torch.manual_seed(0)
    head = ShapeLinearHead()
    path = tmp_path / "shape_head.pth"
    # same layout as ShapeTrainingModel.save_checkpoint / Dinov2ShapeClassifier.load_model
    torch.save({"head_state_dict": head.state_dict(), "classes": list(CLEVR_SHAPES)}, path)

    restored = ShapeLinearHead()
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    restored.load_state_dict(ckpt["head_state_dict"])

    x = torch.randn(2, 768)
    assert torch.equal(head(x), restored(x))
