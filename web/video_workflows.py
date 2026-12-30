"""Named AI Video workflows for the Alpaca video studio."""

from __future__ import annotations

from typing import Any

DEFAULT_VIDEO_WORKFLOW = "ltx-quick-preview"

VIDEO_WORKFLOWS: list[dict[str, Any]] = [
    {
        "id": "ltx-quick-preview",
        "name": "Quick preview",
        "description": "Fast single-stage draft render for checking motion and framing.",
        "mode": "ai-video",
        "quality": "draft",
        "frames": 49,
        "fps": 24,
        "output_format": "video",
        "with_audio": False,
        "requires_references": 0,
        "requires_keyframes": 0,
    },
    {
        "id": "ltx-best-quality",
        "name": "Best quality",
        "description": "Two-stage LTX render: draft, 2x spatial upscale and refine.",
        "mode": "ai-video",
        "quality": "high",
        "frames": 49,
        "fps": 24,
        "output_format": "video",
        "with_audio": False,
        "requires_references": 0,
        "requires_keyframes": 0,
    },
    {
        "id": "ltx-photo-to-video",
        "name": "Photo to video",
        "description": "Animate one selected photo with the high-quality two-stage pipeline.",
        "mode": "ai-video",
        "quality": "high",
        "frames": 49,
        "fps": 24,
        "output_format": "video",
        "with_audio": False,
        "requires_references": 1,
        "requires_keyframes": 0,
    },
    {
        "id": "ltx-story-keyframes",
        "name": "Keyframe story",
        "description": "Smoothly connect ordered keyframes with AI motion stitching.",
        "mode": "stitch",
        "quality": "draft",
        "frames": 49,
        "fps": 24,
        "output_format": "video",
        "with_audio": False,
        "requires_references": 0,
        "requires_keyframes": 2,
    },
    {
        "id": "ltx-with-sound",
        "name": "With sound",
        "description": "Fast LTX render that also generates a synchronized audio track.",
        "mode": "ai-video",
        "quality": "draft",
        "frames": 49,
        "fps": 24,
        "output_format": "video",
        "with_audio": True,
        "requires_references": 0,
        "requires_keyframes": 0,
    },
]


def list_video_workflows() -> list[dict[str, Any]]:
    return [dict(workflow) for workflow in VIDEO_WORKFLOWS]


def get_video_workflow(workflow_id: str) -> dict[str, Any] | None:
    for workflow in VIDEO_WORKFLOWS:
        if workflow["id"] == workflow_id:
            return dict(workflow)
    return None
