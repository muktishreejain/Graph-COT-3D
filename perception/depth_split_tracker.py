"""Depth-split observability — attempted / accepted / rejected / merge-back counts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class DepthSplitTracker:
    original_mask_count: int = 0
    final_mask_count: int = 0
    attempted_splits: int = 0
    accepted_splits: int = 0
    rejected_splits: int = 0
    merged_back: int = 0
    events: List[dict] = field(default_factory=list)

    def record_attempt(self, mask_index: int, parent_area: int, n_parts: int) -> None:
        self.attempted_splits += 1
        self.events.append({
            "mask_index": mask_index,
            "parent_area": parent_area,
            "n_parts": n_parts,
            "status": "attempted",
        })

    def record_accepted(self, mask_index: int, parent_area: int, fragment_areas: List[int]) -> None:
        self.accepted_splits += 1
        self.events.append({
            "mask_index": mask_index,
            "parent_area": parent_area,
            "fragment_areas": fragment_areas,
            "status": "accepted",
        })

    def record_rejected(self, mask_index: int, parent_area: int, reason: str) -> None:
        self.rejected_splits += 1
        self.events.append({
            "mask_index": mask_index,
            "parent_area": parent_area,
            "status": "rejected",
            "reason": reason,
        })

    def record_merged_back(self, mask_index: int, parent_area: int) -> None:
        self.merged_back += 1
        self.events.append({
            "mask_index": mask_index,
            "parent_area": parent_area,
            "status": "merged_back",
        })

    def finalize(self, original_count: int, final_count: int) -> None:
        self.original_mask_count = original_count
        self.final_mask_count = final_count

    def to_dict(self) -> Dict[str, Any]:
        return {
            "original_masks": self.original_mask_count,
            "final_masks": self.final_mask_count,
            "attempted_splits": self.attempted_splits,
            "accepted_splits": self.accepted_splits,
            "rejected_splits": self.rejected_splits,
            "merged_back": self.merged_back,
            "events": self.events,
        }
