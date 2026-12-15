"""Task state management for WebUI sessions."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


@dataclass
class TaskState:
    id: str
    title: str
    work_dir: str
    video_path: str
    english_srt: str
    bilingual_srt: str
    ass_path: str = ""
    output_video: str = ""
    metadata_txt: str = ""
    status: str = "review"  # processing | review | rendered | published
    use_demucs: bool = False
    ass_template: str = "classic"
    font_size: float = 56.0  # 1080p 基准中文字号，英文≈0.6x、注释≈0.5x，前端预览与 ASS 压制共用
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    metadata: dict[str, Any] = field(default_factory=dict)

    def save(self) -> None:
        path = Path(self.work_dir) / "task_state.json"
        path.write_text(
            json.dumps(asdict(self), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, work_dir: Path | str) -> TaskState:
        path = Path(work_dir) / "task_state.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(**data)


def list_tasks(base_dir: Path) -> list[TaskState]:
    """List all tasks with task_state.json in output directory."""
    if not base_dir.exists():
        return []
    tasks: list[TaskState] = []
    for d in sorted(base_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if d.is_dir() and (d / "task_state.json").exists():
            try:
                tasks.append(TaskState.load(d))
            except (json.JSONDecodeError, TypeError):
                continue
    return tasks


def task_choices(base_dir: Path) -> list[tuple[str, str]]:
    """Return Gradio dropdown choices: (label, work_dir)."""
    tasks = list_tasks(base_dir)
    return [(f"{t.title} [{t.status}]", t.work_dir) for t in tasks]
