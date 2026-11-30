"""Package layout, project-root resolution and configuration precedence."""

from __future__ import annotations

import importlib
import os
import pkgutil
import subprocess
import sys
from pathlib import Path

import pytest

import graphspar3d
from graphspar3d.paths import PROJECT_ROOT
from graphspar3d.pipeline_io.config import load_merged_config

REPO = Path(__file__).resolve().parents[1]


def test_project_root_is_repository_root():
    assert PROJECT_ROOT == REPO
    assert (PROJECT_ROOT / "configs" / "pipeline.yaml").is_file()


def test_project_root_env_override(tmp_path):
    env = dict(os.environ, GRAPHSPAR3D_ROOT=str(tmp_path))
    out = subprocess.run(
        [sys.executable, "-c", "from graphspar3d.paths import PROJECT_ROOT; print(PROJECT_ROOT)"],
        cwd=REPO, env=env, capture_output=True, text=True, check=True,
    ).stdout.strip()
    assert Path(out) == tmp_path.resolve()


def test_every_package_module_imports():
    failed = []
    for mod in pkgutil.walk_packages(graphspar3d.__path__, "graphspar3d."):
        try:
            importlib.import_module(mod.name)
        except Exception as exc:  # pragma: no cover - reported below
            failed.append(f"{mod.name}: {type(exc).__name__}: {exc}")
    assert not failed, "\n".join(failed)


def test_prompt_is_packaged_next_to_explain_module():
    assert (Path(graphspar3d.__file__).parent / "explain" / "prompts" / "graph_cot_verify.txt").is_file()


def test_merged_config_holds_paper_pipeline_settings():
    """The pipeline reads the merged configs (not clevr_spatialocc_10k.yaml); see configs/README.md."""
    cfg = load_merged_config()
    assert cfg["stage01_masks"]["points_per_side"] == 32
    assert cfg["stage05_scene_graph"]["backend"] == "heuristic"
    assert cfg["occlusion"]["mode"] == "nearest_behind"
    assert "ordspar_checkpoint" not in cfg["stage05_scene_graph"]


def test_dinov2_default_is_vit_b14_location():
    from graphspar3d.utils.checkpoint_paths import resolve_dinov2_dir

    assert resolve_dinov2_dir().name in ("dinov2_vitb14", "dinov2")
    assert "dinov2_vitb14" in str(load_merged_config()["dinov2"]["path"])


def test_stage05_rejects_non_heuristic_backend():
    from graphspar3d.psg3d.uncertainty.pipeline.stage05_scene_graph import Stage05SceneGraph

    with pytest.raises(ValueError):
        Stage05SceneGraph(backend="ordspar")
